"""Archive local evidence hashes and validate the scoped OPT-012 change."""
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

experiment = Path("cases/gx3_5day_opt012")
source = "cicecore/cicedyn/general/ice_step_mod.py"
patch = subprocess.check_output(["git", "diff", "--", source])
assert patch and b"update_batch" in patch
(experiment / "candidate.patch").write_bytes(patch)
assert not subprocess.check_output([
    "git", "diff", "--", "icepack/columnphysics/icepack_therm_vertical.py"])
for path in [Path(source), *experiment.glob("*.py")]:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

transfers = {}
for mode in ("baseline", "candidate"):
    trace = next((experiment / ("profile_" + mode)).rglob("*.trace.json.gz"))
    with gzip.open(trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_ids = {e["pid"] for e in events if e.get("name") == "process_name"
               and "/device:GPU:" in e.get("args", {}).get("name", "")}
    host = [e for e in events if e.get("ph") == "X" and e["pid"] not in gpu_ids]
    windows = [e for e in host if e["name"] == "radiation_check"]
    assert len(windows) == 5
    selected = [e for e in host if any(
        w["ts"] <= e["ts"] < w["ts"] + w["dur"] for w in windows)]
    correlations = {e["args"]["correlation_id"] for e in selected
                    if "device_id" in e.get("args", {})
                    and "correlation_id" in e["args"]}
    counts = Counter(e["name"] for e in events if e.get("ph") == "X"
                     and e["pid"] in gpu_ids
                     and e.get("args", {}).get("correlation_id") in correlations
                     and "memcpy_details" in e.get("args", {}))
    transfers[mode] = {name: count / 5 for name, count in sorted(counts.items())}
(experiment / "radiation_transfer_types.json").write_text(
    json.dumps(transfers, indent=2) + "\n")

artifacts = {}
for path in sorted(experiment.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts:
        continue
    if (path.name.startswith("cice.runlog.") or path.name == "source.patch"
            or path.suffix in (".nc", ".npz", ".gz", ".xplane")
            or "profile_baseline" in path.parts or "profile_candidate" in path.parts
            or path.name in ("step_mod_before.txt", "therm_vertical_before.txt")):
        artifacts[path.relative_to(experiment).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
(experiment / "local_artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")
subprocess.run(["git", "diff", "--check", "--", source], check=True)
print(json.dumps(dict(syntax="passed", therm1_unchanged=True,
                     local_artifacts=len(artifacts), transfers_per_call=transfers), indent=2))
