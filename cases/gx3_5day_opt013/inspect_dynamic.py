"""Inspect transfer sizes and launch APIs in the saved dynamic traces."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re

experiment = Path("cases/gx3_5day_opt013")
summary = {}
for mode in ("reset_baseline", "reset_candidate", "stress_baseline", "stress_candidate"):
    trace = next((experiment / ("profile_" + mode)).rglob("*.trace.json.gz"))
    with gzip.open(trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_ids = {e["pid"] for e in events if e.get("name") == "process_name"
               and "/device:GPU:" in e.get("args", {}).get("name", "")}
    host = [e for e in events if e.get("ph") == "X" and e["pid"] not in gpu_ids]
    windows = [e for e in host if e["name"] == "dynamic_check"]
    selected = [e for e in host if any(w["ts"] <= e["ts"] < w["ts"] + w["dur"] for w in windows)]
    correlations = {e["args"]["correlation_id"] for e in selected
                    if "device_id" in e.get("args", {}) and "correlation_id" in e["args"]}
    gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_ids
           and e.get("args", {}).get("correlation_id") in correlations]
    gpu_names = Counter(e["name"] for e in gpu)
    api_names = Counter(e["name"] for e in selected if e["name"].startswith("cu"))
    transfer_details = [e["args"]["memcpy_details"] for e in gpu if "memcpy_details" in e["args"]]
    transfer_bytes = Counter()
    for event in gpu:
        details = event.get("args", {}).get("memcpy_details")
        if details is not None:
            transfer_bytes[event["name"]] += int(re.search(r"size:(\d+)", details)[1])
    summary[mode] = dict(calls=len(windows),
        device_events_per_call={k: v / len(windows) for k, v in gpu_names.items()},
        cuda_api_per_call={k: v / len(windows) for k, v in api_names.items()},
        transfer_bytes_per_call={k: v / len(windows) for k, v in transfer_bytes.items()},
        sample_transfer_details=transfer_details[:10])
    print(mode, summary[mode], flush=True)
(experiment / "dynamic_trace_details.json").write_text(json.dumps(summary, indent=2))
