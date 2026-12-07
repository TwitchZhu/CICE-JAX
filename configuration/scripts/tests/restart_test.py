"""Prepare the JAX box2001 10-day versus 5+5-day restart experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import netCDF4 as nc

try:
    from .compare_case import ROOT, compare_cases, index_records, read_namelist
except ImportError:
    from compare_case import ROOT, compare_cases, index_records, read_namelist


def prepare(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"experiment already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    for name, steps in (("continuous", 240), ("first_half", 120), ("resumed", 120)):
        case = output / name
        subprocess.run([sys.executable, str(ROOT / "cice.setup"), "-c", str(case),
                        "--preset", "box2001"], check=True)
        path = case / "ice_in"
        text = path.read_text(encoding="utf-8")
        changes = {"dt": "3600.0", "npt": str(steps), "npt_unit": "'1'",
                   "istep0": "0", "dump_last": ".true.", "write_histrest": ".true.",
                   "restart_dir": "'./restart/'", "pointer_file": "'./ice.restart_file'"}
        if name == "resumed":
            changes.update(runtype="'continue'", use_restart_time=".true.")
        for key, value in changes.items():
            text, count = re.subn(r"(?m)^([ \t]*" + key + r"\s*=\s*).*$",
                                 lambda m: m.group(1) + value, text)
            if count != 1:
                raise ValueError(f"expected one namelist assignment: {key}")
        path.write_text(text, encoding="utf-8", newline="\n")
        meta_path = case / "case.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["initial_namelist_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        metadata["configuration"] += f"; restart workflow {name}, {steps} steps"
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    relative = Path(os.path.relpath(output, ROOT)).as_posix()
    q = shlex.quote
    script = "configuration/scripts/tests/restart_test.py"
    instructions = f"""# box2001 重启连续性测试

在项目根目录执行，使用同一源码版本、镜像和设备设置。连续运行 240 步，与 120+120 步比较。
三个 case 是新建的独立目录；`resumed` 必须先完成 stage，才能运行。

## 本地 / WSL

```bash
python {q(relative + '/continuous/run.py')}
python {q(relative + '/first_half/run.py')}
python {script} stage {q(relative)}
python {q(relative + '/resumed/run.py')}
python {script} compare {q(relative)}
```

## 近思作业提交

在项目根目录使用 SIF 内的 Python 做准备和比较：

```bash
cice_python() {{
  apptainer exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" ./cice_jax.sif python "$@"
}}
```

```bash
sbatch configuration/scripts/machines/submit_jinsi.sh {q(relative + '/continuous')}
sbatch configuration/scripts/machines/submit_jinsi.sh {q(relative + '/first_half')}
```

等待 first_half 作业成功结束，检查日志，再执行：

```bash
cice_python {script} stage {q(relative)}
sbatch configuration/scripts/machines/submit_jinsi.sh {q(relative + '/resumed')}
```

等待 continuous 和 resumed 作业成功结束，再执行：

```bash
cice_python {script} compare {q(relative)}
```

stage 校验第 120 步的日期和核心重启。若存在日平均累积文件则一起复制；标准第 5 天整日边界已清空累积量，
此时通过当天 history 的平均区间确认输出已完成，允许没有累积文件。最后写入 resumed 的指针。
compare 校验两端第 240 步的日期，并用 compare_case 比较最终核心重启，默认 atol=rtol=0。
数值相等仅针对输出状态，不是 NetCDF 文件字节比较；历史输出一致性需另行比较相同时间窗口。
报告写入 cases/comparisons/{output.name}_continuous_vs_resumed/report.md；已有报告不会覆盖。
准备脚本不执行模型或提交作业。随机波浪状态尚未保存，本流程仅支持标准 box2001。
"""
    (output / "README.md").write_text(instructions, encoding="utf-8")
    return output / "README.md"


def checkpoint(case, step):
    entries = read_namelist(case / "ice_in")
    metadata = json.loads((case / "case.json").read_text(encoding="utf-8"))
    if metadata.get("preset") != "box2001":
        raise ValueError("this workflow supports the box2001 preset only")
    if entries.get("wave_spec_type", "").strip("'\"").lower() == "random":
        raise ValueError("random-wave restart state is not serialized")
    if entries.get("days_per_year") != "360" or entries.get("use_leap_years", "").lower() != ".false.":
        raise ValueError("box2001 workflow requires the 360-day calendar")
    records, issues = index_records(case, "restart")
    if issues:
        raise ValueError("; ".join(issues[:5]))
    key = max(records, key=lambda item: item[2])
    path, _ = records[key]
    with nc.Dataset(path) as dataset:
        if int(dataset.istep1) != step:
            raise ValueError(f"{case}: expected final step {step}, got {dataset.istep1}")
    start = (f"{int(entries['year_init']):04d}-{int(entries['month_init']):02d}-"
             f"{int(entries['day_init']):02d} 00:00:00")
    expected = nc.num2date(int(entries["sec_init"]) + step * float(entries["dt"]),
                          "seconds since " + start, calendar="360_day").isoformat()
    if key[2] != expected:
        raise ValueError(f"{case}: checkpoint date {key[2]} != expected {expected}")
    return path, key


def stage(output):
    output = Path(output)
    first, resumed = output / "first_half", output / "resumed"
    path, key = checkpoint(first, 120)
    source_config = read_namelist(first / "ice_in")
    target_config = read_namelist(resumed / "ice_in")
    allowed = {"runtype", "use_restart_time"}
    if any(source_config.get(k) != target_config.get(k)
           for k in source_config.keys() | target_config.keys() if k not in allowed):
        raise ValueError("first_half and resumed configurations changed; expected identical physics and output settings")
    if target_config.get("runtype") != "'continue'" or target_config.get("use_restart_time", "").lower() != ".true.":
        raise ValueError("resumed must use runtype=continue and use_restart_time=true")
    if any((resumed / "history").iterdir()) or any((resumed / "restart").iterdir()) or (resumed / "ice.restart_file").exists():
        raise FileExistsError("resumed already contains results or staged restart files")
    if source_config.get("histfreq", "").replace(" ", "") != "'d','x','x','x','x'":
        raise ValueError("stage supports the standard box2001 daily history stream")
    if source_config.get("histfreq_n", "").replace(" ", "") != "1,1,1,1,1" or not source_config.get("hist_avg", "").lower().startswith(".true."):
        raise ValueError("stage requires daily averaged box2001 output")
    if source_config.get("history_file") != "'iceh'" or source_config.get("hist_suffix", "").replace(" ", "") != "'x','x','x','x','x'":
        raise ValueError("stage requires the standard box2001 history naming")
    stamp = key[2]
    seconds = int(stamp[11:13]) * 3600 + int(stamp[14:16]) * 60 + int(stamp[17:19])
    histrest = first / "restart" / f"iceh_rd.{stamp[:10]}-{seconds:05d}.nc"
    sources = [path]
    if histrest.is_file():
        with nc.Dataset(histrest) as dataset:
            for name in ("time_beg", "avgct", "albcnt1", "snwcnt1"):
                if name not in dataset.variables:
                    raise ValueError(f"{histrest}: missing accumulator {name}")
        sources.append(histrest)
    else:
        # accum_hist resets daily sums before restart writing and omits an empty histrest.
        history, errors = index_records(first, "history")
        closed = any(item[1] == "360_day" and item[3] and item[3][-1] == stamp for item in history)
        if seconds != 0 or errors or not closed:
            raise ValueError("missing history accumulator and no completed daily averaging interval at checkpoint")
    for source in sources:
        with source.open("rb") as reader, (resumed / "restart" / source.name).open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    with (resumed / "ice.restart_file").open("x", encoding="utf-8") as pointer:
        pointer.write(f"./restart/{path.name}\n")
    return resumed / "ice.restart_file"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare", help="Create fresh JAX cases and instructions; do not run them.")
    create.add_argument("--output", type=Path, default=Path("cases/box2001_restart"))
    resume = sub.add_parser("stage", help="After first_half finishes, copy its checkpoint and accumulators.")
    resume.add_argument("experiment", type=Path)
    compare = sub.add_parser("compare", help="Compare completed continuous and resumed final states.")
    compare.add_argument("experiment", type=Path)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--atol", type=float, default=0.0)
    compare.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            print(prepare(args.output))
        elif args.action == "stage":
            print(stage(args.experiment))
        else:
            a, b = args.experiment / "continuous", args.experiment / "resumed"
            checkpoint(a, 240)
            checkpoint(b, 240)
            output = args.output or ROOT / "cases/comparisons" / f"{args.experiment.name}_continuous_vs_resumed"
            status = compare_cases(a, b, output, kind="restart", latest=True,
                                   atol=args.atol, rtol=args.rtol, check_config=True)
            print(output / "report.md")
            return status
    except (OSError, ValueError, KeyError, AttributeError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
