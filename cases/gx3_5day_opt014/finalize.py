"""Verify the accepted function text and archive local OPT-014 evidence hashes."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess

experiment = Path("cases/gx3_5day_opt014")
source = Path("cicecore/cicedyn/dynamics/ice_transport_remap.py")
test = Path("test/test_remap_integrals.py")
module = ast.parse(source.read_text())
function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "transport_integrals")
candidate = ast.parse((experiment / "candidate_integrals.txt").read_text()).body[0]
assert ast.dump(function) == ast.dump(candidate)
patch = subprocess.check_output(["git", "diff", "--", str(source)])
assert b"mtsums, mtxsums, mtysums, tracer_fluxes = [], [], [], []" in patch
(experiment / "candidate.patch").write_bytes(patch)
for path in [source, test, *experiment.glob("*.py")]:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
subprocess.run(["git", "diff", "--check", "--", str(source), str(test)], check=True)
assert not subprocess.check_output(["git", "diff", "--", "icepack/columnphysics/icepack_therm_vertical.py"])

capture = json.loads((experiment / "baseline_capture/metadata.json").read_text())
previous = json.loads(Path("cases/gx3_5day_opt013/dyn_candidate3/metadata.json").read_text())
assert capture["output_sha256"] == previous["output_sha256"]
stages = list(csv.DictReader((experiment / "baseline_capture/timing/stages.csv").open()))
selected = [r for r in stages if 31 <= int(r["step"]) <= 60]
assert sorted({int(r["step"]) for r in selected}) == list(range(31, 61))
summary = {name: sum(float(r["execution_seconds"]) for r in selected if r["stage"] == name)*1000/30
           for name in sorted({r["stage"] for r in selected})}
(experiment / "diagnostic_stages.json").write_text(json.dumps(dict(steps=[31, 60], mean_ms=summary,
    note="Diagnostic run includes detailed synchronization, profiling and a step-50 input snapshot."), indent=2))

artifacts = {}
for path in sorted(experiment.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts:
        continue
    if (path.name.startswith("cice.runlog.") or path.name == "source.patch"
            or path.suffix in (".nc", ".gz", ".pb")):
        artifacts[path.relative_to(experiment).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
(experiment / "local_artifacts.json").write_text(json.dumps(artifacts, indent=2))
print(json.dumps(dict(syntax="passed", prototype_matches_production=True, therm1_unchanged=True,
    capture_outputs_match_previous=True, local_artifacts=len(artifacts)), indent=2))
