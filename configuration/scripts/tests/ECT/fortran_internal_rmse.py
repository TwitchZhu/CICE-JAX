"""Compute the within-Fortran ECT reference from the extracted Xingyi archive."""

import argparse
import csv
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from netCDF4 import Dataset, num2date
import numpy as np


DATES = ("20050101", "20050401", "20050701", "20051001")
MEMBERS = tuple(f"m{i:02d}" for i in range(1, 11))
STEPS = (0, 1, 6, 24, 120, 720, 1440, 2160)
FIELDS = {"aice": ("aicen", "T", "1"), "hi": ("vicen", "T", "m"),
          "hs": ("vsnon", "T", "m"), "uvel": ("uvel", "U", "m/s"),
          "vvel": ("vvel", "U", "m/s")}
REGIONS = ("north", "south", "global")


def read_grid(nc):
    t = nc["tmask"][:].filled(0)
    if t.shape != (384, 320) or not np.isin(t, (0, 1)).all():
        raise ValueError(f"Invalid gx1 T mask: {nc.filepath()}")
    t = t.astype(bool)
    # NE corner of four T cells; gx1 is cyclic in i and the northern row is land.
    if t[-1].any():
        raise ValueError("Expected the gx1 northern land boundary")
    east_pair = t & np.roll(t, -1, axis=1)
    u = np.zeros_like(t)
    u[:-1] = east_pair[:-1] & east_pair[1:]
    if "umask" in nc.variables and not np.array_equal(nc["umask"][:].filled(0), u):
        raise ValueError(f"Native U mask differs from the derived mask: {nc.filepath()}")
    grid = {"tmask": t, "umask": u}
    for key, ocean in (("TLAT", t), ("ULAT", u)):
        var = nc[key]
        lat = var[:].filled(np.nan)
        if var.dimensions != ("nj", "ni") or not np.all(np.abs(lat[ocean]) <= 90):
            raise ValueError(f"Invalid {key} on ocean cells: {nc.filepath()}")
        grid[key] = np.where(ocean, lat, np.nan)
    return grid


def load_snapshot(path, step, stamp, grid):
    fields = {}
    with Dataset(path) as nc:
        if step == 0:
            time = nc["time"]
            if len(time) != 1 or num2date(time[0], time.units, time.calendar).isoformat() != stamp.isoformat():
                raise ValueError(f"Initial time mismatch: {path}")
            for key, values in read_grid(nc).items():
                if not np.array_equal(values, grid[key], equal_nan=True):
                    raise ValueError(f"{key} differs across ensemble: {path}")
        elif (nc.istep1, nc.myear, nc.mmonth, nc.mday, nc.msec) != (
                step, stamp.year, stamp.month, stamp.day, stamp.hour * 3600):
            raise ValueError(f"Restart time mismatch: {path}")
        for name, (key, loc, unit) in FIELDS.items():
            var = nc[key]
            dims = ("time",) if step == 0 else ()
            if loc == "T":
                dims += ("nc" if step == 0 else "ncat",)
            if (var.dimensions != dims + ("nj", "ni") or var.dtype != np.dtype("f8")
                    or (step == 0 and var.units != unit)):
                raise ValueError(f"Unexpected {key} dimensions, precision or units: {path}")
            raw = var[0] if step == 0 else var[:]
            if raw.shape != ((5, 384, 320) if loc == "T" else (384, 320)):
                raise ValueError(f"Unexpected {key} shape: {path}")
            ocean = grid[loc.lower() + "mask"]
            valid = raw[..., ocean]
            if np.ma.is_masked(valid) or not np.isfinite(valid).all():
                raise ValueError(f"Invalid ocean values in {key}: {path}")
            # Keep the original category axis and summation order used by the JAX collector.
            field = raw.sum(axis=0, dtype=np.float64) if loc == "T" else raw
            fields[name] = np.asarray(field[ocean])
    return fields


def calculate(source, out, kmt):
    with (source / "members.tsv").open() as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if len(rows) != 40 or {tuple(r[:2]) for r in rows} != {(d, m) for d in DATES for m in MEMBERS}:
        raise ValueError("Expected the 40 unique date/member pairs in members.tsv")
    with Dataset(source / DATES[0] / MEMBERS[0] / "iceh_ic.2005-01-01-00000.nc") as nc:
        grid = read_grid(nc)
    if kmt is not None:
        reference = np.fromfile(kmt, dtype=">i4").reshape(384, 320) > 0
        if not np.array_equal(reference, grid["tmask"]):
            raise ValueError(f"T mask differs from {kmt}")
    with Dataset(out / "grid_gx1.nc", "w") as nc:
        nc.createDimension("nj", 384)
        nc.createDimension("ni", 320)
        for key, values in grid.items():
            lat = key.endswith("LAT")
            var = nc.createVariable(key, "f8" if lat else "i1", ("nj", "ni"), zlib=True)
            var.units = "degrees_north" if lat else "1"
            var[:] = np.ma.masked_invalid(values) if lat else values
    north = {loc: grid[loc + "LAT"][grid[loc.lower() + "mask"]] >= 0 for loc in ("T", "U")}
    season_means = np.empty((4, len(STEPS), len(FIELDS), 3))
    header = ["step", "field", "unit", "region", "grid_points"]
    with ((out / "pairwise_rmse.csv").open("w", newline="") as pf,
          (out / "seasonal_rmse.csv").open("w", newline="") as sf,
          (out / "four_season_rmse.csv").open("w", newline="") as ff):
        pairs, seasonal, four = (csv.writer(f) for f in (pf, sf, ff))
        pairs.writerow(["start", "valid_time", *header, "member_a", "member_b", "rmse"])
        seasonal.writerow(["start", "valid_time", *header, "pairs", "D_F"])
        four.writerow([*header, "seasons", "mean_F"])
        for di, date in enumerate(DATES):
            start = datetime.strptime(date, "%Y%m%d")
            for member in MEMBERS:
                folder = source / date / member
                nml = (folder / "ice_in").read_text()
                logs = list(folder.glob("cice.runlog.*"))
                if (len(logs) != 1 or "CICE COMPLETED SUCCESSFULLY" not in logs[0].read_text(errors="replace")
                        or f"/{date}/{member}/iced_perturbed.nc'" not in nml
                        or not re.search(r"ew_boundary_type\s*=\s*'cyclic'", nml)
                        or not re.search(r"ns_boundary_type\s*=\s*'open'", nml)):
                    raise ValueError(f"Check member identity, boundaries and completion: {folder}")
            for si, step in enumerate(STEPS):
                stamp = start + timedelta(hours=step)
                prefix = "iced" if step else "iceh_ic"
                file = f"{prefix}.{stamp:%Y-%m-%d}-{stamp.hour * 3600:05d}.nc"
                fields = [load_snapshot(source / date / m / file, step, stamp, grid) for m in MEMBERS]
                for vi, (name, (_, loc, unit)) in enumerate(FIELDS.items()):
                    nh = north[loc]
                    counts = (int(nh.sum()), int((~nh).sum()), len(nh))
                    values = []
                    for a, b in combinations(range(len(MEMBERS)), 2):
                        squared = np.square(fields[a][name] - fields[b][name])
                        rmses = np.sqrt([squared[nh].mean(), squared[~nh].mean(), squared.mean()])
                        values.append(rmses)
                        for region, count, rmse in zip(REGIONS, counts, rmses):
                            pairs.writerow([date, stamp.isoformat(), step, name, unit, region,
                                            count, MEMBERS[a], MEMBERS[b], rmse])
                    means = np.mean(values, axis=0)
                    season_means[di, si, vi] = means
                    for region, count, value in zip(REGIONS, counts, means):
                        seasonal.writerow([date, stamp.isoformat(), step, name, unit, region, count, 45, value])
            print(f"{date}: 10 members, 8 snapshots, 45 pairs per field/region/time", flush=True)
        averages = season_means.mean(axis=0)
        for si, step in enumerate(STEPS):
            for vi, (name, (_, loc, unit)) in enumerate(FIELDS.items()):
                nh = north[loc]
                for region, count, value in zip(REGIONS, (nh.sum(), (~nh).sum(), len(nh)), averages[si, vi]):
                    four.writerow([step, name, unit, region, count, 4, value])
    write_report(out)


def write_report(out):
    with (out / "four_season_rmse.csv").open() as handle:
        average = {(row["field"], row["region"]): float(row["mean_F"])
                   for row in csv.DictReader(handle) if row["step"] == "2160"}
    with (out / "seasonal_rmse.csv").open() as handle:
        by_season = {(row["start"], row["field"], row["region"]): float(row["D_F"])
                     for row in csv.DictReader(handle) if row["step"] == "2160"}
    lines = ["# gx1 Intel Fortran 集合内部差异", "",
             "2005 年四季各 10 个成员，共读取 320 份瞬时场。北、南半球分别采用自身的集合差异作为 JAX 对照基线。", "",
             "## 第 90 天的四季平均 RMSE", "",
             "| 变量 | 单位 | 北半球 | 南半球 | 全球 |", "|---|---|---:|---:|---:|"]
    for name, (_, _, unit) in FIELDS.items():
        values = " | ".join(f"{average[name, region]:.6g}" for region in REGIONS)
        lines.append(f"| `{name}` | {unit} | {values} |")
    lines += ["", "## 第 90 天各季、各半球的集合内部差异", "",
              "| 起报日期 | 半球 | 密集度 aice | 等效冰厚 hi (m) | 等效雪厚 hs (m) | uvel (m/s) | vvel (m/s) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for date in DATES:
        for region, label in (("north", "北"), ("south", "南")):
            values = " | ".join(f"{by_season[date, name, region]:.6g}" for name in FIELDS)
            lines.append(f"| {date} | {label} | {values} |")
    lines += ["", "每季先对每一对成员计算固定海洋格点的等权 RMSE，再对 45 对取算术平均。表内各季权重相同。"
              "第 0 步用于核对初始化，其余七个时效用于积分评价。", "",
              "厚度和密集度先沿五个冰厚类别求和。T 掩码取自初始 history，U 掩码由四个相邻 T 格点构造。"
              "北半球采用各变量所在网格纬度 ≥ 0 的有效点，南半球采用纬度 < 0 的有效点。开水区参与统计。", "",
              "逐季与逐时效结果见 [seasonal_rmse.csv](seasonal_rmse.csv)，四季汇总见 "
              "[four_season_rmse.csv](four_season_rmse.csv)，逐对明细见 [pairwise_rmse.csv](pairwise_rmse.csv)。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted batch directory containing members.tsv")
    parser.add_argument("output", type=Path, help="New directory for the Fortran reference")
    parser.add_argument("--kmt", type=Path, help="Cross-check the T mask with the gx1 binary KMT file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".ect-rmse-") as scratch:
        out = Path(scratch) / "results"
        out.mkdir()
        calculate(args.source, out, args.kmt)
        out.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
