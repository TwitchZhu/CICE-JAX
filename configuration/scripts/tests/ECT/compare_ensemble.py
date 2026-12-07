"""Compare four unperturbed JAX runs with the paired gx1 Intel ensemble."""

import argparse
import csv
from datetime import datetime, timedelta
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from netCDF4 import Dataset, num2date
import numpy as np

from fortran_internal_rmse import DATES, MEMBERS, STEPS, FIELDS, REGIONS, read_grid, load_snapshot
from jinsi_ect_fields import BASE_SHA256, sha256


def summary(f, j):
    return [f, j, (j / f if f else None), (100 * (j - f) / f if f else None)]


def compare(intel, jax, baseline, output):
    with (baseline / "seasonal_rmse.csv").open() as stream:
        refs = {(r["start"], int(r["step"]), r["field"], r["region"]): float(r["D_F"])
                for r in csv.DictReader(stream)}
    with Dataset(baseline / "grid_gx1.nc") as nc:
        grid = read_grid(nc)
    means = np.empty((4, 8, 5, 3, 2, 2))  # season, lead, field, region, metric, comparison
    header = ["step", "field", "unit", "region", "grid_points"]
    metrics = ("RMSE", "MAE")
    with ((output / "pairwise.csv").open("w", newline="") as pf,
          (output / "seasonal.csv").open("w", newline="") as sf,
          (output / "four_season.csv").open("w", newline="") as ff):
        pairs, seasons, four = map(csv.writer, (pf, sf, ff))
        pairs.writerow(["start", "valid_time", *header, "member_a", "member_b", *metrics])
        seasons.writerow(["start", "valid_time", *header, "metric", "D_F", "D_J", "ratio", "increase_pct"])
        four.writerow([*header, "metric", "mean_F", "mean_J", "ratio", "increase_pct"])
        for di, date in enumerate(DATES):
            start = datetime.strptime(date, "%Y%m%d")
            case = jax / date / "unperturbed"
            check = json.loads((case / "initial_check.json").read_text())
            config = json.loads((case / "case.json").read_text())
            logs = list(case.glob("cice.runlog.*"))
            if (len(logs) != 1 or "CICE COMPLETED SUCCESSFULLY" not in logs[0].read_text(errors="replace")
                    or check["source_sha256"] != BASE_SHA256[start.month] or check["difference_count"] != 0
                    or check["fields_sha256"] != sha256(case / "fields.nc")
                    or config["initial_namelist_sha256"] != sha256(case / "ice_in")):
                raise ValueError(f"Input, output or completion check failed for {date}")
            with Dataset(case / "fields.nc") as nc:
                actual_grid = read_grid(nc)
                for key, ref in grid.items():
                    if key.endswith("mask"):
                        match = np.array_equal(ref, actual_grid[key])
                    else:
                        match = (np.allclose(ref, actual_grid[key], equal_nan=True, rtol=0, atol=1e-10)
                                 and np.array_equal(ref >= 0, actual_grid[key] >= 0))
                    if not match:
                        raise ValueError(f"{date}: grid mismatch for {key}")
                if not np.array_equal(nc["step"][:], STEPS):
                    raise ValueError(f"{date}: step mismatch")
                times = num2date(nc["time"][:], nc["time"].units, nc["time"].calendar)
                for si, step in enumerate(STEPS):
                    stamp = start + timedelta(hours=step)
                    if times[si].isoformat() != stamp.isoformat():
                        raise ValueError(f"{date}: time mismatch at {step}")
                    prefix = "iced" if step else "iceh_ic"
                    name = f"{prefix}.{stamp:%Y-%m-%d}-{stamp.hour * 3600:05d}.nc"
                    members = [load_snapshot(intel / date / m / name, step, stamp, grid) for m in MEMBERS]
                    for vi, (field, (_, loc, unit)) in enumerate(FIELDS.items()):
                        mask = grid[loc.lower() + "mask"]
                        north = grid[loc + "LAT"][mask] >= 0
                        counts = (int(north.sum()), int((~north).sum()), len(north))
                        v = nc[field]
                        if (v.dimensions != ("time", "nj", "ni") or v.units != unit
                                or v.dtype != np.dtype("f8") or v.grid != loc):
                            raise ValueError(f"{date}: invalid {field} metadata")
                        trial = v[si][mask]
                        if np.ma.is_masked(trial) or not np.isfinite(trial).all():
                            raise ValueError(f"{date}/{step}: invalid ocean values for {field}")
                        samples = [m[field] for m in members] + [np.asarray(trial)]
                        stats = []
                        pair_ids = [*combinations(range(10), 2), *((i, 10) for i in range(10))]
                        for a, b in pair_ids:
                            diff = np.abs(samples[a] - samples[b])
                            parts = (diff[north], diff[~north], diff)
                            errors = [(np.sqrt(np.square(p).mean()), p.mean()) for p in parts]
                            for region, n, (rmse, mae) in zip(REGIONS, counts, errors):
                                pairs.writerow([date, stamp.isoformat(), step, field, unit, region, n,
                                                MEMBERS[a], "JAX" if b == 10 else MEMBERS[b], rmse, mae])
                            stats.append(errors)
                        means[di, si, vi] = np.stack((np.mean(stats[:45], axis=0),
                                                       np.mean(stats[45:], axis=0)), axis=-1)
                        for ri, region in enumerate(REGIONS):
                            if not np.isclose(means[di, si, vi, ri, 0, 0], refs[date, step, field, region],
                                              atol=0, rtol=1e-13):
                                raise ValueError(f"Stored Fortran baseline mismatch: {date}/{step}/{field}/{region}")
                            for mi, metric in enumerate(metrics):
                                seasons.writerow([date, stamp.isoformat(), step, field, unit, region, counts[ri],
                                                  metric, *summary(*means[di, si, vi, ri, mi])])
            print(f"{date}: validated and compared all eight times", flush=True)
        average = means.mean(axis=0)
        for si, step in enumerate(STEPS):
            for vi, (field, (_, loc, unit)) in enumerate(FIELDS.items()):
                mask = grid[loc.lower() + "mask"]
                nh = np.count_nonzero(grid[loc + "LAT"][mask] >= 0)
                for ri, (region, n) in enumerate(zip(REGIONS, (nh, mask.sum() - nh, mask.sum()))):
                    for mi, metric in enumerate(metrics):
                        four.writerow([step, field, unit, region, n, metric, *summary(*average[si, vi, ri, mi])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("intel", "jax", "baseline", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        out = Path(scratch) / "results"
        out.mkdir()
        compare(args.intel, args.jax, args.baseline, out)
        out.rename(args.output)
