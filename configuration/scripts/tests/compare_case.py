"""Compare two case directories and write one Markdown report (no model imports)."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import netCDF4 as nc
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MAIN_VARIABLES = ("aice", "aicen", "hi", "vicen", "hs", "vsnon", "uvel", "vvel")
CALENDARS = {"365_day": "noleap", "366_day": "all_leap", "gregorian": "standard"}


def read_namelist(path):
    """Read scalar/array text for auditing the generated one-assignment-per-line format."""
    if not path.is_file():
        return {}
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        # A '!' inside a quoted path is not a comment.
        line = re.split(r"!(?=(?:[^'\"]|'[^']*'|\"[^\"]*\")*$)", line, maxsplit=1)[0].strip()
        if "=" in line and not line.startswith("&"):
            name, value = line.split("=", 1)
            entries[name.strip().lower()] = value.strip().rstrip(",").strip()
    return entries


def index_records(case, kind, paths=None):
    """Index actual dates and averaging intervals; duplicate keys are errors."""
    records, issues = {}, []
    entries = read_namelist(case / "ice_in")
    calendar = "unspecified"
    if entries.get("days_per_year") == "360":
        calendar = "360_day"
    elif entries.get("use_leap_years", "").lower() == ".true.":
        calendar = "standard"
    elif entries.get("days_per_year") == "365":
        calendar = "noleap"
    files = sorted(paths if paths is not None else (case / kind).glob("*.nc"))
    for path in files:
        try:
            with nc.Dataset(path) as dataset:
                if kind == "restart":
                    # History accumulators have time_beg/avgct, not core ice state.
                    if "avgct" in dataset.variables or "time_beg" in dataset.variables:
                        continue
                    if "aicen" not in dataset.variables:
                        continue
                    date = []
                    for names in (("myear", "nyr"), ("mmonth", "month"), ("mday",), ("msec", "sec")):
                        attr = next((name for name in names if name in dataset.ncattrs()), None)
                        if attr is None:
                            raise ValueError(f"missing restart date: {names}")
                        date.append(int(dataset.getncattr(attr)))
                    year, month, day, seconds = date
                    stamp = f"{year:04d}-{month:02d}-{day:02d}T{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
                    rows = [((kind, calendar, stamp, (), "state"), None)]
                else:
                    if "time" not in dataset.variables:
                        if any(name in dataset.variables for name in MAIN_VARIABLES):
                            raise ValueError("state/history variables without CF time")
                        continue  # Static grid metadata is not a time sample.
                    time = dataset.variables["time"]
                    cal = CALENDARS.get(getattr(time, "calendar", "standard"), getattr(time, "calendar", "standard"))
                    dates = nc.num2date(time[:], time.units, calendar=cal, only_use_cftime_datetimes=True)
                    bounds_name = getattr(time, "bounds", "")
                    bounds = None
                    if bounds_name:
                        var = dataset.variables[bounds_name]
                        if var.shape != (time.size, 2):
                            raise ValueError("time bounds must have shape (time, 2)")
                        bound_cal = getattr(var, "calendar", cal)
                        if CALENDARS.get(bound_cal, bound_cal) != cal:
                            raise ValueError("time and time bounds calendars differ")
                        bounds = nc.num2date(var[:], getattr(var, "units", time.units),
                                            calendar=cal, only_use_cftime_datetimes=True)
                    initial = "initial" if "iceh_ic" in path.name else "history"
                    rows = []
                    for i, date in enumerate(np.atleast_1d(dates)):
                        if bounds is not None and not bounds[i][0] <= date <= bounds[i][1]:
                            raise ValueError("time lies outside its averaging interval")
                        interval = tuple(t.isoformat() for t in bounds[i]) if bounds is not None else ()
                        rows.append(((kind, cal, date.isoformat(), interval, initial), i))
                for key, record in rows:
                    if key in records:
                        issues.append(f"duplicate time/stream: {path.name} and {records[key][0].name}: {key}")
                    else:
                        records[key] = (path, record)
        except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError) as error:
            issues.append(f"{path.name}: {error}")
    if not records:
        issues.append(f"{case}: no comparable {kind} records")
    return records, issues


def read_field(variable, record):
    dimensions = list(variable.dimensions)
    selection = [slice(None)] * variable.ndim
    if "time" in dimensions:
        axis = dimensions.index("time")
        if record is None:
            if variable.shape[axis] != 1:
                raise ValueError("restart field has multiple time records")
            record = 0
        selection[axis] = record
        dimensions.pop(axis)
    data = np.ma.asarray(variable[tuple(selection)], dtype=np.float64)
    return dimensions, data


def compare_cases(case_a, case_b, output, kind="both", latest=False, variables=None,
                  atol=None, rtol=None, check_config=False, logs=(None, None)):
    """Return 0 for reported/within tolerance, 1 for numerical failure, 2 for incomplete data."""
    case_a, case_b, output = Path(case_a), Path(case_b), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    if not case_a.is_dir() or not case_b.is_dir():
        raise ValueError("both inputs must be existing case directories")
    if latest and kind != "restart":
        raise ValueError("--latest requires --kind restart")
    if any(value is not None and (not np.isfinite(value) or value < 0) for value in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    explicit = atol is not None or rtol is not None
    atol, rtol = atol or 0.0, rtol or 0.0
    lines = ["# Case 比较报告", "", f"- Case A：`{case_a}`", f"- Case B：`{case_b}`",
             f"- 范围：{kind}" + ("，各自最后一个 checkpoint" if latest else "，全部可配对记录"),
             "- 依据模拟日期和日历配对记录。时间平均场同时核对平均区间。",
             "- 完整性检查核对两端的输出覆盖范围。计划步数的完成情况可通过日志和最终步数核查。", ""]
    issues, notes = [], set()
    # n, squared error, squared A norm, max abs, tolerance violations, paired records
    metrics = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0, 0])
    pairs = 0
    for category in (("history", "restart") if kind == "both" else (kind,)):
        a, errors_a = index_records(case_a, category)
        b, errors_b = index_records(case_b, category)
        issues.extend(errors_a + errors_b)
        if category == "restart" and any(key[1] == "unspecified" for key in (*a, *b)):
            # ice_in is optional; an unknown calendar is not evidence of a different calendar.
            a = {(key[0], "unspecified", *key[2:]): value for key, value in a.items()}
            b = {(key[0], "unspecified", *key[2:]): value for key, value in b.items()}
        for label, records in (("A", a), ("B", b)):
            dates = sorted(key[2] for key in records)
            lines.append(f"- {category} {label}：{len(dates)} 条；" + (f"{dates[0]} → {dates[-1]}" if dates else "无数据"))
        if latest:
            a = {key: a[key] for key in a if key[2] == max(k[2] for k in a)}
            b = {key: b[key] for key in b if key[2] == max(k[2] for k in b)}
        for label, missing in (("B", a.keys() - b.keys()), ("A", b.keys() - a.keys())):
            if missing:
                issues.append(f"{category}: {label} 缺少 {len(missing)} 个时间/平均区间；首项 {min(missing)}")
        for key in sorted(a.keys() & b.keys()):
            path_a, row_a = a[key]
            path_b, row_b = b[key]
            pairs += 1
            with nc.Dataset(path_a) as da, nc.Dataset(path_b) as db:
                if category == "restart":
                    if "istep1" not in da.ncattrs() or "istep1" not in db.ncattrs():
                        issues.append(f"{key[2]}: 缺少 restart istep1")
                    elif da.istep1 != db.istep1:
                        issues.append(f"{key[2]}: restart istep1 不同 ({da.istep1}/{db.istep1})")
                    if key[1] == "unspecified":
                        notes.add("restart 至少一端缺少 ice_in 日历佐证，仅匹配日期属性与步数；未验证日历一致性。")
                if variables:
                    names = set(variables)
                else:
                    names = {name for dataset in (da, db) for name, var in dataset.variables.items()
                             if {"ni", "nj"} <= set(var.dimensions) and np.issubdtype(var.dtype, np.number)}
                for name in sorted(names):
                    tag = f"{category}/{name}"
                    if name not in da.variables or name not in db.variables:
                        issues.append(f"{key[2]} {tag}: 一端缺少变量")
                        continue
                    va, vb = da.variables[name], db.variables[name]
                    try:
                        dims_a, x = read_field(va, row_a)
                        dims_b, y = read_field(vb, row_b)
                        if len(set(dims_a)) != len(dims_a) or set(dims_a) != set(dims_b) or len(dims_a) != len(dims_b):
                            raise ValueError(f"维度名不一致: {dims_a}/{dims_b}")
                        y = np.transpose(y, [dims_b.index(dim) for dim in dims_a])
                        if x.shape != y.shape:
                            raise ValueError(f"形状不一致: {x.shape}/{y.shape}")
                        unit_a, unit_b = getattr(va, "units", None), getattr(vb, "units", None)
                        if unit_a != unit_b:
                            raise ValueError(f"单位不一致: {unit_a!r}/{unit_b!r}")
                        if unit_a is None:
                            notes.add("部分字段未声明单位；这些字段按原始数值比较，单位未验证。")
                        if getattr(va, "cell_methods", "") != getattr(vb, "cell_methods", ""):
                            raise ValueError("cell_methods 不同，统计含义不一致")
                        mx, my = np.ma.getmaskarray(x), np.ma.getmaskarray(y)
                        mismatched = int(np.count_nonzero(mx != my))
                        bad = int(np.count_nonzero((~mx & ~np.isfinite(x.data)) | (~my & ~np.isfinite(y.data))))
                        if mismatched or bad:
                            issues.append(f"{key[2]} {tag}: mask 不同 {mismatched}，非有限值位置 {bad}")
                        valid = ~mx & ~my & np.isfinite(x.data) & np.isfinite(y.data)
                        xv, yv = x.data[valid], y.data[valid]
                        if not xv.size:
                            notes.add(f"{tag}：至少一条记录无共同有效格点。")
                            continue
                        difference = yv - xv
                        m = metrics[tag]
                        m[0] += xv.size
                        m[1] += float(np.sum(difference * difference))
                        m[2] += float(np.sum(xv * xv))
                        m[3] = max(m[3], float(np.max(np.abs(difference))))
                        m[4] += int(np.count_nonzero(np.abs(difference) > atol + rtol * np.abs(xv)))
                        m[5] += 1
                    except (ValueError, TypeError, IndexError) as error:
                        issues.append(f"{key[2]} {tag}: {error}")
    if not metrics:
        issues.append("没有可比较的有效数值样本")
    elif not variables and not any(tag.split("/")[-1] in MAIN_VARIABLES for tag in metrics):
        issues.append("主要状态变量的有效样本数为 0。状态比较需要至少一个有有效样本的主要状态变量。")
    if variables:
        for name in variables:
            if not any(tag.endswith("/" + name) for tag in metrics):
                issues.append(f"请求变量 {name} 没有有效数值样本")
    if check_config:
        config_a, config_b = read_namelist(case_a / "ice_in"), read_namelist(case_b / "ice_in")
        lines += ["", "## 配置核查", "", "仅核查逐行赋值文本；路径、并行布局和续跑设置的差异需按实验目的解释。"]
        if not config_a or not config_b:
            lines.append("至少一端缺少可读 ice_in，未验证配置。")
        differences = [name for name in config_a.keys() | config_b.keys() if config_a.get(name) != config_b.get(name)]
        lines.append(f"差异或缺项 {len(differences)} 个。")
        for name in sorted(differences)[:30]:
            lines.append(f"- `{name}`：A `{config_a.get(name, '缺项')}`；B `{config_b.get(name, '缺项')}`")
        if len(differences) > 30:
            lines.append("仅列前 30 项。")
    if any(path is not None for path in logs):
        lines += ["", "## 日志核查", "", "从指定日志核查完成标记，从输出文件核查时间和字段覆盖范围。"]
        for label, path in zip(("A", "B"), logs):
            if path is None:
                continue
            try:
                log = Path(path).read_text(encoding="utf-8", errors="replace")
                completed = "CICE COMPLETED SUCCESSFULLY" in log
                steps = re.findall(r"istep1\s*[:=]\s*(\d+)", log)
                lines.append(f"- {label} `{path}`：完成标记={completed}；最后出现的 istep1={steps[-1] if steps else '未找到'}。")
                if not completed:
                    issues.append(f"{label} 指定日志没有 CICE 成功结束标记")
                if "Traceback (most recent call last)" in log:
                    issues.append(f"{label} 指定日志包含 Python traceback")
            except OSError as error:
                issues.append(f"{label} 日志无法读取：{error}")
    failed = explicit and any(m[4] for m in metrics.values())
    verdict = "INCOMPLETE：输入不完整或不可比" if issues else ("FAIL：超过给定容差" if failed else
              "PASS：所比较有效数值在给定容差内" if explicit else "已统计差异。数值通过判定所需的容差尚待指定。")
    lines += ["", "## 结果", "", verdict, "",
              f"配对记录 {pairs}；有有效样本的字段 {len(metrics)}。",
              f"容差：abs(B−A) ≤ {atol:g} + {rtol:g} × abs(A)。" if explicit else "未指定数值容差。",
              "RMSE = sqrt(sum((B−A)²)/N)，相对 L2 = sqrt(sum((B−A)²)/sum(A²))；",
              "以 A 为参考，对各配对时刻的共同有效格点等权累积。A 全零且 B 含非零值时，相对 L2 未定义。",
              "PASS 表示参与比较的有效数值均满足给定容差。"]
    tags = sorted(metrics)
    if variables:
        groups = [("指定变量", tags)]
    else:
        groups = [("主要变量", [tag for tag in tags if tag.split("/")[-1] in MAIN_VARIABLES])]
        if explicit and atol == 0 and rtol == 0:
            groups.append(("其他变量", [tag for tag in tags if tag.split("/")[-1] not in MAIN_VARIABLES]))
    for title, fields in groups:
        if fields:
            lines += ["", f"### {title}（{len(fields)} 项）", "",
                      "| 字段 | 样本数 | 最大绝对差 | RMSE | 相对 L2 |", "| --- | ---: | ---: | ---: | ---: |"]
        for tag in fields:
            n, square, norm, maximum, _, _ = metrics[tag]
            relative = f"{np.sqrt(square / norm):.6g}" if norm else ("0" if square == 0 else "未定义")
            lines.append(f"| {tag} | {n} | {maximum:.6g} | {np.sqrt(square / n):.6g} | {relative} |")
    if explicit:
        exceeded = [tag for tag in sorted(metrics) if metrics[tag][4]]
        lines.append(f"\n超容差字段 {len(exceeded)} 个：" + (", ".join(exceeded[:30]) or "无") + ("（仅列前 30）" if len(exceeded) > 30 else ""))
    lines += ["", "## 完整性与说明", ""]
    unique_issues = list(dict.fromkeys(issues))
    lines += [f"- {item}" for item in unique_issues[:30]] or ["- 两端已索引输出的时间和字段结构匹配。"]
    if len(unique_issues) > 30:
        lines.append(f"- 另有 {len(unique_issues) - 30} 项，简报仅列前 30 项。")
    lines += [f"- {note}" for note in sorted(notes)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 2 if issues else 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_a", type=Path)
    parser.add_argument("case_b", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kind", choices=("both", "history", "restart"), default="both")
    parser.add_argument("--latest", action="store_true", help="Compare only each case's latest restart.")
    parser.add_argument("--variables", nargs="+")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--log-a", type=Path, help="Optional explicit run log for case A.")
    parser.add_argument("--log-b", type=Path, help="Optional explicit run log for case B.")
    args = parser.parse_args()
    output = args.output or ROOT / "cases/comparisons" / f"{args.case_a.name}_vs_{args.case_b.name}"
    try:
        status = compare_cases(args.case_a, args.case_b, output, args.kind, args.latest,
                               args.variables, args.atol, args.rtol, args.check_config, (args.log_a, args.log_b))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(output / "report.md")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
