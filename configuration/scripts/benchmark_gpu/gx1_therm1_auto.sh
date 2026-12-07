#!/usr/bin/env bash
# Run one grid-derived policy; an optional completed reference supplies the numerical comparison.
set -euo pipefail
case_dir=$(realpath -m "${1:?Provide a new case directory}")
input=$(realpath "${2:?Provide the input root containing CICE_data}")
percent=${3:-10}
alignment=${4:-1}
reference=${5:-}
if [[ -n "$reference" ]]; then reference=$(realpath -e "$reference"); fi
scripts=$(cd "$(dirname "$0")" && pwd)
bash "$scripts/gx1_sustained_baseline.sh" "$case_dir" "$input" \
    --therm1-batch-percent "$percent" --therm1-batch-alignment "$alignment" \
    --profile --profile-steps 65 65 --dispatch-diagnostics
profiles=("$case_dir"/profiles/cice.runlog.*)
python "$scripts/summarize_dispatch_trace.py" "${profiles[0]}" --expect-physics-steps 65 65 || echo "Trace unavailable" >&2
PYTHONPATH="$scripts" python - "$case_dir" "${profiles[0]}" "$reference" <<'PY'
import json
import sys
from pathlib import Path
from compare_therm1 import compare_cases

case, profile = map(Path, sys.argv[1:3])
config = json.loads((profile / "therm1_batch_config.json").read_text())
window = json.loads((profile / "timing/window_summary.json").read_text())
stable = window["sustained_integration"]
trace_path = profile / "dispatch_trace.json"
therm1 = json.loads(trace_path.read_text()).get("therm1", {}) if trace_path.exists() else {}
report = dict(selected_config=config, window=window, therm1_gpu_span_ms_65=therm1.get("gpu_span_ms"),
              graph_launches_65=therm1.get("cuda_graph_launches_in_host_scope"),
              numerics={"status": "reference not supplied"})
if sys.argv[3]:
    try:
        fields = compare_cases(case.parent, [case.name], reference_case=Path(sys.argv[3]))[case.name]["exact_fields"]
        report["numerics"] = dict(status="exact", fields=fields, reference=sys.argv[3])
    except (ValueError, OSError) as error:
        report["numerics"] = dict(status="failed", reason=str(error), reference=sys.argv[3])
with (case / "result.json").open("x") as out:
    json.dump(report, out, indent=2)
print("Selected therm1 configuration:", config)
print(f"{stable['mean_wall_ms']:.3f} ms/step, {stable['mean_gpu_percent']:.2f}% GPU, {report['numerics']}")
if report["numerics"]["status"] == "failed" or stable["status"] != "measured":
    raise SystemExit("See result.json for validation details")
PY
