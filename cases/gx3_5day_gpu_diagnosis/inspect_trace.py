"""Inspect trace coverage before choosing the analysis intervals."""
from collections import Counter
import gzip
import json
from pathlib import Path

directory = Path(__file__).resolve().parent
trace = next(directory.glob("profile/plugins/profile/*/*.trace.json.gz"))
events = json.load(gzip.open(trace))["traceEvents"]
metadata = [e for e in events if e.get("ph") == "M"]
gpu_pids = {e["pid"] for e in metadata if e["name"] == "process_name"
            and "/device:GPU:" in e["args"]["name"]}
gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_pids]
anchors = [e for e in events if e.get("name") == "clock_calibration"]
probes = [e for e in gpu if "clock_probe" in e.get("args", {}).get("hlo_module", "")]
print("events", len(events), "gpu", len(gpu))
print("metadata", json.dumps(metadata))
print("anchors", json.dumps(anchors))
print("probes", json.dumps(probes))
print("steps", json.dumps([e for e in events if e.get("name") == "model_step"]))
print("gpu examples", json.dumps(gpu[:8]))
print("gpu streams", Counter(e["tid"] for e in gpu))
print("modules", Counter(e.get("args", {}).get("hlo_module", "") for e in gpu).most_common(40))
print("host names", Counter(e.get("name") for e in events if e.get("ph") == "X"
                            and e["pid"] not in gpu_pids).most_common(45))
print("transfers", json.dumps([e for e in gpu if "memcpy" in e["name"].lower()][:8]))
