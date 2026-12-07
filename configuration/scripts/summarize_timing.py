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
parser.add_argument("--window", nargs=2, type=int, metavar=("FIRST", "LAST"))
parser.add_argument("--sustained-gpu", action="store_true")
args = parser.parse_args()
if args.sustained_gpu and not (args.window and args.gpu_samples):
    parser.error("Sustained GPU reporting requires a window and a telemetry file")
if args.window and not 1 <= args.window[0] <= args.window[1]:
    parser.error("Window requires 1 <= FIRST <= LAST")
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
        profiling_seconds=costs["profiling"],
        evp_compile_seconds=sum(row["compile_seconds"] for row in evp) if evp else "",
        evp_execution_seconds=sum(row["execution_seconds"] for row in evp) if evp else "",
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
        "blank EVP timings indicate steps without a standalone EVP measurement; full physics timing still includes EVP",
        "step GPU averages are coarse device-wide samples with the device's own averaging period; they do not resolve individual kernels",
        "initial output is included in TIMING_TOTAL and may have no timestep stage record",
    ])
(output / "definitions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
if args.window:
    first, last = args.window
    selected = [row for row in steps if first <= row["step"] <= last]
    if [row["step"] for row in selected] != list(range(first, last + 1)):
        parser.error("The requested timing window is incomplete")
    walls = [row["logged_wall_seconds"] * 1000 for row in selected]
    window_summary = dict(first_step=first, last_step=last, steps=len(selected),
                          wall_mean_ms=statistics.mean(walls), wall_median_ms=statistics.median(walls),
                          total=total[0],
                          compile_seconds=sum(row["compile_seconds"] for row in selected),
                          output_seconds=sum(row["output_seconds"] for row in selected),
                          profiling_seconds=sum(row["profiling_seconds"] for row in selected))
    measured = [row for row in stages if first <= row["step"] <= last]
    window_summary["stages"] = {name: dict(
        measured_steps=len({row["step"] for row in measured if row["stage"] == name}),
        execution_ms_per_window_step=sum(row["execution_seconds"] for row in measured
                                         if row["stage"] == name) * 1000 / len(selected)
    ) for name in sorted({row["stage"] for row in measured})}
    left = min(row["start_monotonic"] for row in selected) + 1
    right = max(row["end_monotonic"] for row in selected) - 1
    gpu_window = [(stamp, value) for stamp, value in samples if left <= stamp <= right]
    values = [value for stamp, value in gpu_window]
    stamps = [left] + [stamp for stamp, value in gpu_window] + [right]
    window_summary["gpu"] = dict(samples=len(values), trim_seconds=1,
        mean_percent=statistics.mean(values) if values else None,
        median_percent=statistics.median(values) if values else None,
        min_percent=min(values) if values else None, max_percent=max(values) if values else None,
        max_sample_gap_seconds=max(b - a for a, b in zip(stamps, stamps[1:])))
    window_summary["notes"] = [
        "GPU values are device-wide utilization samples, not per-module utilization or SM occupancy.",
        "Sampling excludes one second at each window edge; device averaging periods may overlap.",
        "Nested stages overlap their parents; detailed stage synchronization adds overhead.",
        "Check compilation/output/profiling overlap and sampling gaps before comparing performance.",
    ]
    if args.sustained_gpu:
        marker = re.findall(
            rf"^SUSTAINED_GPU first={first} last={last} start=([\d.]+) end=([\d.]+) "
            r"preload_seconds=([\d.]+) slabs=(\d+)$", text, re.M)
        if len(marker) != 1:
            parser.error("Missing or ambiguous preloaded integration interval")
        start, end, preload = map(float, marker[0][:3])
        # Keep the device's utilization lookback inside the integration window.
        # Both ends retain the same conservative one-second guard as normal runs.
        inside = [(t, v) for t, v in samples if start + 1 <= t <= end - 1]
        excluded = sorted({phase for phase, a, b in phases
                           if phase != "run" and a < end and b > start})
        issues = []
        if excluded:
            issues.append(f"overlapping phases: {', '.join(excluded)}")
        if not inside:
            issues.append("no interior GPU samples")
        stamps = [start + 1, *(t for t, _ in inside), end - 1]
        max_gap = max(b - a for a, b in zip(stamps, stamps[1:]))
        if max_gap > 2.1 or any(not 0 <= v <= 100 for _, v in inside):
            issues.append("incomplete or invalid one-second GPU telemetry")
        duration = end - start
        sustained = dict(status="unavailable" if issues else "measured", issues=issues,
                         sample_period_ms=1000, edge_trim_seconds=1, samples=len(inside),
                         max_sample_gap_seconds=max_gap, start_monotonic=start, end_monotonic=end,
                         mean_gpu_percent=statistics.mean(v for _, v in inside) if not issues else None,
                         mean_wall_ms=duration * 1000 / len(selected), preload_seconds=preload,
                         wall_with_preload_ms=(duration + preload) * 1000 / len(selected),
                         preloaded_field_records=int(marker[0][3]))
        window_summary["sustained_integration"] = sustained
    (output / "window_summary.json").write_text(json.dumps(window_summary, indent=2), encoding="utf-8")
    if args.sustained_gpu:
        if issues:
            parser.error("Sustained GPU baseline unavailable: " + ", ".join(issues))
        print(f"Sustained integration steps {first}-{last}: {sustained['mean_gpu_percent']:.2f}% GPU, "
              f"{len(inside)} samples, {sustained['mean_wall_ms']:.3f} ms/step; "
              f"including input preload {sustained['wall_with_preload_ms']:.3f} ms/step")
    print(f"Steps {first}-{last}: wall mean {statistics.mean(walls):.3f} ms; "
          f"GPU mean {window_summary['gpu']['mean_percent']}%; samples {len(values)}")
print(f"Exported {len(steps)} steps and {len(stages)} stage calls to {output}")
