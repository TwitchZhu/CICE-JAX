#!/usr/bin/env bash
# Compare therm1 active batch capacity or background group size on one GPU.
set -euo pipefail
suite=$(realpath -m "${1:?Provide a new comparison directory}")
input=$(realpath "${2:?Provide the input root containing CICE_data}")
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
scripts=$(cd "$(dirname "$0")" && pwd)
baseline=batch4096
baseline_group=4
profile=(--profile --profile-steps 65 65)
case ${3:-batch-size} in
    batch-size)   candidate=batch8192; candidate_options=(--therm1-batch-size 8192 --therm1-background-group-size 2) ;;
    background-6) candidate=batch4096_group6; candidate_options=(--therm1-batch-size 4096 --therm1-background-group-size 6) ;;
    percent-10-20)
        candidate=percent10_background20
        candidate_options=(--therm1-batch-percent 10 --therm1-batch-alignment 1)
        profile+=(--dispatch-diagnostics)
        ;;
    three-segments)
        baseline=batch4096_group6
        baseline_group=6
        candidate=three_segments
        candidate_options=(--therm1-batch-size 4096 --therm1-background-group-size 6 --therm1-three-segments)
        profile+=(--dispatch-diagnostics)
        ;;
    *) echo "Choose batch-size, background-6, three-segments or percent-10-20" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$suite")"
mkdir "$suite"

bash "$scripts/gx1_sustained_baseline.sh" "$suite/$baseline" "$input" \
    --therm1-batch-size 4096 --therm1-background-group-size "$baseline_group" "${profile[@]}"
bash "$scripts/gx1_sustained_baseline.sh" "$suite/$candidate" "$input" \
    "${candidate_options[@]}" "${profile[@]}"
for file in ice_in source_sha256.txt conda-explicit.txt; do
    cmp "$suite/$baseline/$file" "$suite/$candidate/$file"
done
for name in "$baseline" "$candidate"; do
    python "$scripts/summarize_dispatch_trace.py" "$suite/$name"/profiles/cice.runlog.* \
        --expect-physics-steps 65 65 || echo "Trace unavailable for $name" >&2
done

PYTHONPATH="$scripts${PYTHONPATH:+:$PYTHONPATH}" python - "$suite" "$baseline" "$candidate" <<'PY'
import csv
import json
import sys
from pathlib import Path

from compare_therm1 import compare_cases

suite = Path(sys.argv[1])
baseline_name, candidate_name = sys.argv[2:]
cases = {}
for name in (baseline_name, candidate_name):
    profile, = (suite / name / "profiles").glob("cice.runlog.*")
    options = json.loads((profile / "environment.json").read_text())["options"]
    window = json.loads((profile / "timing/window_summary.json").read_text())
    stable = window["sustained_integration"]
    trace_path = profile / "dispatch_trace.json"
    trace = json.loads(trace_path.read_text()) if trace_path.exists() else {}
    module = trace.get("therm1", {"status": "unavailable"})
    cases[name] = {
        "therm1_batch_size": options["therm1_batch_size"],
        "therm1_background_group_size": (None if options.get("therm1_three_segments")
                                        else options["therm1_background_group_size"]),
        "window": window, "physics_trace_65": trace.get("physics_steps", []),
        "trace_coverage": trace.get("physics_coverage", {"status": "unavailable"}),
        "therm1_trace_65": {k: v for k, v in module.items()
                            if k not in ("scopes", "largest_gaps", "readbacks")},
        "therm1_readbacks_65": len(module["readbacks"]) if "readbacks" in module else None,
    }
    if candidate_name in ("three_segments", "percent10_background20"):
        cases[name]["therm1_layout"] = ("three_segments" if options["therm1_three_segments"] else
                                        "percentage" if options.get("therm1_batch_percent") else "fixed_groups")
        cases[name]["therm1_dispatch_65"] = json.loads((profile / "dispatch_counts.json").read_text())["therm1"]
        if candidate_name == "percent10_background20":
            layout = json.loads((profile / "therm1_batch_config.json").read_text())
            cases[name].update(therm1_batch_size=layout["batch_size"],
                               therm1_background_group_size=layout["background_group_size"],
                               resolved_config=layout)
        with (profile / "gpu.csv").open() as stream:
            samples = csv.DictReader(stream, skipinitialspace=True)
            cases[name]["sampled_peak_device_memory_mib"] = max(
                (int(row["memory.used [MiB]"]) for row in samples
                 if row.get("memory.used [MiB]", "").isdigit()), default=None)
    print(f"{name}: {stable['mean_wall_ms']:.3f} ms/step, GPU {stable['mean_gpu_percent']:.2f}%")
base, candidate = (row["window"]["sustained_integration"] for row in cases.values())
report = {"cases": cases, "wall_change_percent": 100 * (candidate["mean_wall_ms"] / base["mean_wall_ms"] - 1),
          "gpu_change_percentage_points": candidate["mean_gpu_percent"] - base["mean_gpu_percent"]}
try:
    result = compare_cases(suite, [candidate_name], reference_case=suite / baseline_name)[candidate_name]
except (ValueError, OSError) as error:
    report["numerics"] = {"status": "failed", "reason": str(error)}
else:
    report["numerics"] = {"status": "exact", "fields": result["exact_fields"],
                          "candidate_sha256": result["output_sha256"]}
if candidate_name == "percent10_background20":
    report["best_config"] = None
    if report["numerics"]["status"] == "exact" and all(
        w["status"] == "measured" and not w["issues"] for w in (base, candidate)
    ):
        name = min(cases, key=lambda key: cases[key]["window"]["sustained_integration"]["mean_wall_ms"])
        stable = cases[name]["window"]["sustained_integration"]
        report["best_config"] = dict(case=name, **cases[name]["resolved_config"],
                                     mean_wall_ms=stable["mean_wall_ms"], mean_gpu_percent=stable["mean_gpu_percent"],
                                     run_args=("--therm1-batch-percent 10" if name == candidate_name else
                                               "--therm1-batch-size 4096 --therm1-background-group-size 4"))
        print("Faster validated configuration:", report["best_config"])
output = suite / "comparison.json"
with output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(f"Wall change {report['wall_change_percent']:+.2f}%, numerics {report['numerics']['status']}: {output}")
if report["numerics"]["status"] == "failed":
    raise SystemExit(report["numerics"]["reason"])
PY
