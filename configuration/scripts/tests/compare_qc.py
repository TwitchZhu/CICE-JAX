"""Validate two daily QC histories, then run the supplied CICE official QC algorithm."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import netCDF4 as nc
import numpy as np

try:
    from .compare_case import ROOT, index_records
except ImportError:
    from compare_case import ROOT, index_records

MIN_SAMPLES = 1825


def validate_history(case_a, case_b):
    """Check the assumptions made by CICE's sorted, one-file-per-day float32 reader."""
    files_a = sorted((case_a / "history").glob("iceh_inst.*.nc"))
    files_b = sorted((case_b / "history").glob("iceh_inst.*.nc"))
    if len(files_a) != len(files_b) or len(files_a) < MIN_SAMPLES:
        raise ValueError(f"QC requires equal daily sample counts >= {MIN_SAMPLES}; got {len(files_a)}/{len(files_b)}")
    # Upstream uses startswith(), so reject any files it would read beyond our validated list.
    for case, files in ((case_a, files_a), (case_b, files_b)):
        if {p.name for p in (case / "history").iterdir() if p.name.startswith("iceh_inst.")} != {p.name for p in files}:
            raise ValueError(f"{case}: unexpected iceh_inst entry outside validated NetCDF files")
    a, errors_a = index_records(case_a, "history", files_a)
    b, errors_b = index_records(case_b, "history", files_b)
    if errors_a or errors_b:
        raise ValueError("; ".join((errors_a + errors_b)[:5]))
    if a.keys() != b.keys() or len(a) != len(files_a):
        raise ValueError("QC time/calendar coverage differs, or files contain multiple records")
    keys = sorted(a)
    if any(key[3] for key in keys):
        raise ValueError("QC requires instantaneous daily hi, not time-averaged output")
    if [a[key][0] for key in keys] != files_a or [b[key][0] for key in keys] != files_b:
        raise ValueError("filename ordering disagrees with actual time ordering used by official QC")
    geometry = None
    fill_values = [None, None]
    means = [[], []]
    previous = None
    for path_a, path_b in zip(files_a, files_b):
        pair_mask = None
        for side, path in enumerate((path_a, path_b)):
            with nc.Dataset(path) as ds:
                time = ds.variables["time"]
                if time.size != 1:
                    raise ValueError(f"{path}: QC expects one time record per file")
                date = nc.num2date(time[:], time.units, getattr(time, "calendar", "standard"))[0]
                if side == 0:
                    if previous is not None and (date - previous).total_seconds() != 86400:
                        raise ValueError(f"{path}: daily cadence has a gap or duplicate")
                    previous = date
                hi = ds.variables["hi"]
                if hi.dimensions not in (("nj", "ni"), ("time", "nj", "ni")):
                    raise ValueError(f"{path}: hi dimensions unsupported by official reader: {hi.dimensions}")
                if getattr(hi, "units", "").strip() != "m":
                    raise ValueError(f"{path}: hi units must be m")
                if "mean" in getattr(hi, "cell_methods", "").lower():
                    raise ValueError(f"{path}: hi must be instantaneous")
                fill = float(hi._FillValue)
                if not np.isfinite(fill) or (fill_values[side] is not None and fill_values[side] != fill):
                    raise ValueError(f"{path}: official QC requires a constant finite hi _FillValue")
                fill_values[side] = fill
                if "scale_factor" in hi.ncattrs() or "add_offset" in hi.ncattrs():
                    raise ValueError(f"{path}: packed hi is unsupported by the official QC reader")
                field = np.ma.asarray(hi[:]).reshape(len(ds.dimensions["nj"]), len(ds.dimensions["ni"]))
                mask = np.ma.getmaskarray(field)
                if np.any(~np.isfinite(field.data[~mask])) or np.any(field.data[mask] != fill):
                    raise ValueError(f"{path}: invalid hi values or masks not represented by _FillValue")
                if side == 0:
                    pair_mask = mask
                elif not np.array_equal(pair_mask, mask):
                    raise ValueError(f"{path}: A/B hi masks differ")
                current = []
                for name in ("TLAT", "TLON", "tarea"):
                    variable = ds.variables[name]
                    if variable.dimensions != ("nj", "ni"):
                        raise ValueError(f"{path}: unsupported {name} dimensions")
                    values = np.ma.asarray(variable[:])
                    if np.any(~np.isfinite(values.compressed())):
                        raise ValueError(f"{path}: invalid {name}")
                    current.append((values, getattr(variable, "units", "")))
                if geometry is None:
                    geometry = current
                else:
                    for name, (x, ux), (y, uy) in zip(("TLAT", "TLON", "tarea"), geometry, current):
                        if ux != uy or x.shape != y.shape or not np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y)) or not np.array_equal(x.compressed(), y.compressed()):
                            raise ValueError(f"{path}: {name} geometry/units changed across cases or time")
                area = current[2][0]
                lat, lon = current[0][0], current[1][0]
                if current[0][1] not in ("degrees_north", "degrees_N") or current[1][1] not in ("degrees_east", "degrees_E"):
                    raise ValueError(f"{path}: official QC requires latitude/longitude in degrees")
                if np.any(~mask & (np.ma.getmaskarray(lat) | np.ma.getmaskarray(lon) | np.ma.getmaskarray(area))):
                    raise ValueError(f"{path}: missing geometry at valid hi cells")
                valid = ~mask & ~np.ma.getmaskarray(area)
                if not np.any(valid) or np.any(area.data[valid] <= 0):
                    raise ValueError(f"{path}: no valid positive-area samples")
                means[side].append(float(np.sum(field.data[valid] * area.data[valid]) / np.sum(area.data[valid])))
    return keys, means


def run_official(source, case_a, case_b):
    qc = source / "configuration/scripts/tests/QC"
    script = qc / "cice.t-test.py"
    tables = [qc / "CICE_t_critical_p0.8.nc", qc / "CICE_Lookup_Table_p0.8_n1825.nc"]
    for path in (script, *tables):
        if not path.is_file():
            raise FileNotFoundError(f"official QC reference missing: {path}")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (script, *tables)}
    # Run main unchanged apart from plotting; scratch logs/tables never enter the case directories.
    bootstrap = """import importlib.util, sys
spec = importlib.util.spec_from_file_location('cice_official_qc', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.plot_data = lambda *args, **kwargs: None
module.plot_two_stage_failures = lambda *args, **kwargs: None
sys.argv = [sys.argv[1], *sys.argv[2:]]
module.main()
"""
    with tempfile.TemporaryDirectory(prefix="cice_qc_") as temporary:
        for table in tables:
            shutil.copyfile(table, Path(temporary) / table.name)
        result = subprocess.run([sys.executable, "-c", bootstrap, str(script.resolve()),
                                 (case_a / "history").resolve().as_posix(),
                                 (case_b / "history").resolve().as_posix(), "--verbose"],
                                cwd=temporary, capture_output=True, text=True)
        log_path = Path(temporary) / "qc_log.txt"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if "Traceback (most recent call last)" in result.stderr or re.search(r"(?:score|fraction|value)\s*=\s*(?:nan|inf)\b", log, re.I):
        status, verdict = 2, "INCOMPLETE：官方 QC 执行错误或统计量无效"
    elif result.returncode == 0 and "Quality Control Test PASSED" in log:
        status, verdict = 0, "PASS：官方两阶段检验和南北半球 skill 检验通过（仅 hi）"
    elif result.returncode == 0 and "Data is bit-for-bit.  No need to run QC test" in log:
        status, verdict = 0, "官方 QC 豁免：筛选后的 hi 差异域为空；不代表所有格点或所有变量 BFB"
    elif result.returncode != 0 and "Quality Control Test FAILED" in log:
        status, verdict = 1, "FAIL：官方 QC 判定失败（仅 hi）"
    else:
        status, verdict = 2, f"INCOMPLETE：官方 QC 未给出可识别结论，退出码 {result.returncode}"
    details = log if status != 2 else log + "\n" + result.stdout + "\n" + result.stderr
    return status, verdict, details, hashes


def compare_qc(case_a, case_b, source, output):
    case_a, case_b, source, output = map(Path, (case_a, case_b, source, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    lines = ["# QC 比较报告", "", f"- Case A：`{case_a}`", f"- Case B：`{case_b}`",
             f"- CICE 来源：`{source}`", "",
             "调用指定源码中的完整 QC main：hi 两阶段检验及南北半球 quadratic skill 检验。",
             "沿用官方 float32、0.01 m 筛选及查表逻辑；仅停用绘图。QC 结果不代表其他状态变量的一致性。", ""]
    try:
        keys, means = validate_history(case_a, case_b)
        lines += [f"数据覆盖：{keys[0][2]} → {keys[-1][2]}；{len(keys)} 个连续日样本，日历 {keys[0][1]}。",
                  "时间、坐标、面积、hi 单位及两端缺测位置已校验。覆盖完整不等于独立验证作业正常结束。",
                  f"每日瞬时输出的格点面积加权 hi，全时段均值：A={np.mean(means[0]):.8g} m，B={np.mean(means[1]):.8g} m。",
                  f"该日序列差异 RMSE={np.sqrt(np.mean((np.asarray(means[1]) - means[0]) ** 2)):.8g} m。",
                  "此概要不参与官方 QC 判定；hi 沿用文件定义，不再乘 aice。", ""]
        status, verdict, log, hashes = run_official(source, case_a, case_b)
        lines += ["## 判定", "", verdict, "", "## 官方摘要", ""]
        summary = [line for line in log.splitlines() if any(word in line.lower() for word in
                   ("passed", "failed", "score", "fraction", "bit-for-bit", "error", "traceback"))]
        if status == 2:
            summary = log.splitlines()[-25:]
        lines += ["```text", *summary[:30], "```", "", "## 参考版本", ""]
        lines += [f"- `{name}` SHA256：`{digest}`" for name, digest in hashes.items()]
    except (OSError, ValueError, KeyError, AttributeError, IndexError, TypeError) as error:
        status = 2
        lines += ["## 判定", "", "INCOMPLETE：未执行或未完成官方 QC。", "", str(error)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_a", type=Path)
    parser.add_argument("case_b", type=Path)
    parser.add_argument("--cice-root", required=True, type=Path, help="CICE source containing official QC script and both lookup tables.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "cases/comparisons" / f"{args.case_a.name}_vs_{args.case_b.name}_qc"
    try:
        status = compare_qc(args.case_a, args.case_b, args.cice_root, output)
    except OSError as error:
        parser.exit(2, f"{error}\n")
    print(output / "report.md")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
