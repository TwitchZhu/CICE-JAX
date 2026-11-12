"""Export measured step/stage timings; nested stages overlap their parents."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("--gpu-samples", type=Path)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
text = args.log.read_text(encoding="utf-8")
total = re.search(r"^TIMING_TOTAL completed=.*$", text, re.M)
if total is None or "completed=true" not in total[0] or "compilation_measured=true" not in total[0]:
    parser.error("A completed timing summary with measured compilation is required")
phases = [(phase, float(start), float(end)) for phase, start, end in re.findall(
    r"TIMING_INTERVAL phase=([\w.]+) start_monotonic=([\d.]+) end_monotonic=([\d.]+)", text)]
samples = []
if args.gpu_samples:
    with args.gpu_samples.open() as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        if "sample_monotonic" not in reader.fieldnames:
            parser.error("GPU samples need sample_monotonic receipt timestamps; wall-clock conversion is not reliable in WSL")
        samples = [(float(row["sample_monotonic"]), float(row["utilization.gpu [%]"])) for row in reader]

stages = []
for step, stage, seconds, sync, start, end in re.findall(
        r"TIMING step=(\d+) stage=([\w.]+) seconds=([\d.]+) sync_seconds=([\d.]+) "
        r"step_stage_seconds=[\d.]+ start_monotonic=([\d.]+) end_monotonic=([\d.]+)", text):
    start, end = float(start), float(end)
    costs = {"compile": 0., "output": 0., "profiling": 0.}
    for phase, left, right in phases:
        category = "output" if phase in ("history.write", "restart") else phase
        if category in costs:
            costs[category] += max(0., min(end, right) - max(start, left))
    stages.append(dict(step=int(step), stage=stage, start_monotonic=start, end_monotonic=end,
        elapsed_seconds=end-start, compile_seconds=costs["compile"], output_seconds=costs["output"],
        execution_seconds=max(0., end-start-sum(costs.values())), profiling_seconds=costs["profiling"],
        sync_seconds=float(sync)))
if not stages:
    parser.error("No stage intervals found; this log predates start/end timestamp instrumentation")

steps = []
wall = {int(step): float(seconds) for step, seconds in re.findall(
    r"TIMING_WALL step=(\d+) seconds=([\d.]+)", text)}
for step in sorted({row["step"] for row in stages}):
    roots = [row for row in stages if row["step"] == step and "." not in row["stage"]]
    if not roots:
        continue
    start = min(row["start_monotonic"] for row in roots)
    end = max(row["end_monotonic"] for row in roots)
    costs = {"compile": 0., "output": 0., "profiling": 0.}
    for phase, left, right in phases:
        category = "output" if phase in ("history.write", "restart") else phase
        if category in costs:
            costs[category] += max(0., min(end, right) - max(start, left))
    gpu = [value for stamp, value in samples if start <= stamp < end]
    evp = [row for row in stages if row["step"] == step and row["stage"] == "physics.horizontal.evp"]
    steps.append(dict(step=step, start_monotonic=start, end_monotonic=end,
        elapsed_seconds=end-start, logged_wall_seconds=wall.get(step, ""), compile_seconds=costs["compile"],
        execution_seconds=max(0., end-start-sum(costs.values())), output_seconds=costs["output"],
        profiling_seconds=costs["profiling"], evp_compile_seconds=sum(row["compile_seconds"] for row in evp),
        evp_execution_seconds=sum(row["execution_seconds"] for row in evp),
        gpu_samples=len(gpu), gpu_sample_mean_percent=statistics.mean(gpu) if gpu else ""))

summary = []
for stage in sorted({row["stage"] for row in stages}):
    rows = [row for row in stages if row["stage"] == stage]
    stable = [row["execution_seconds"] for row in rows if 11 <= row["step"] <= 119]
    summary.append(dict(stage=stage, calls=len(rows), measured_steps=len({row["step"] for row in rows}),
        elapsed_seconds=sum(row["elapsed_seconds"] for row in rows),
        compile_seconds=sum(row["compile_seconds"] for row in rows),
        execution_seconds=sum(row["execution_seconds"] for row in rows),
        output_seconds=sum(row["output_seconds"] for row in rows),
        stable_11_119_execution_mean=statistics.mean(stable) if stable else "",
        stable_11_119_execution_median=statistics.median(stable) if stable else ""))

output = args.output or args.log.parent / "timing" / args.log.name
output.mkdir(parents=True, exist_ok=True)
for filename, rows in (("steps.csv", steps), ("stages.csv", stages), ("stage_summary.csv", summary)):
    with (output / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
metadata = dict(log=str(args.log), total=total[0], steps=len(steps), stage_calls=len(stages),
    definitions=[
        "compile includes JAX tracing, lowering, backend compilation/cache loading; merged phase intervals are intersected with each measured stage",
        "execution excludes measured compilation, output and profiler control; includes dispatch/waits and is not pure GPU kernel time",
        "nested stages overlap parents; do not sum stage_summary rows",
        "step interval spans its first to last measured root stage, including consumed forcing; logged_wall_seconds also includes remaining driver overhead",
        "default detailed physics coverage is steps 1-7; --detailed-timing measures every step with additional synchronization",
        "step GPU averages are coarse device-wide samples with the device's own averaging period; they do not resolve individual kernels",
        "initial output is included in TIMING_TOTAL and may have no timestep stage record",
    ])
(output / "definitions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Exported {len(steps)} steps and {len(stages)} stage calls to {output}")
