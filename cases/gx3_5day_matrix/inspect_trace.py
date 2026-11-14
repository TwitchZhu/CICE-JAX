"""Inspect existing fused therm1 device events without changing execution."""
from collections import Counter
import gzip
import json
from pathlib import Path

experiment = Path(__file__).resolve().parent
trace = next((experiment.parent / "gx3_5day_picard/profiles/gpu_control_checked_baseline").glob(
    "plugins/profile/*/*.trace.json.gz"))
events = json.load(gzip.open(trace))["traceEvents"]
gpu_pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and "/device:GPU:" in e["args"]["name"]}
gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_pids
       and "memcpy_details" not in e.get("args", {})]
times, counts = Counter(), Counter()
for event in gpu:
    operation = event.get("args", {}).get("tf_op", "unattributed")
    times[operation] += event["dur"]
    counts[operation] += 1
result = dict(source=str(trace.relative_to(experiment.parent)), calls=5,
              examples=gpu[:3], operations=[dict(operation=op, device_ms_per_call=t/5000,
                                                kernels_per_call=counts[op]/5)
                                           for op, t in times.most_common()])
(experiment / "existing_trace.json").write_text(json.dumps(result, indent=2))
print(json.dumps(dict(examples=gpu[:2], operations=result["operations"][:15]), indent=2))
