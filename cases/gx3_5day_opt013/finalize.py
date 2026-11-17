"""Record scoped source changes and hashes of local experiment artifacts."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

experiment = Path("cases/gx3_5day_opt013")
sources = ["cicecore/cicedyn/general/ice_step_mod.py", "test/test_dynamic_history_reset.py"]
patch = subprocess.check_output(["git", "diff", "--", *sources])
assert b"_dynamic_history_compiled" in patch
(experiment / "candidate.patch").write_bytes(patch)
assert not subprocess.check_output([
    "git", "diff", "--", "icepack/columnphysics/icepack_therm_vertical.py"])
for path in [*(Path(name) for name in sources), *experiment.glob("*.py")]:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
subprocess.run(["git", "diff", "--check", "--", *sources], check=True)

artifacts = {}
for path in sorted(experiment.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts:
        continue
    if (path.name.startswith("cice.runlog.") or path.name == "source.patch"
            or path.suffix == ".nc" or any(part.startswith("profile_") for part in path.parts[:-1])):
        artifacts[path.relative_to(experiment).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
(experiment / "local_artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")
print(json.dumps(dict(syntax="passed", scoped_whitespace="passed", therm1_unchanged=True,
                     local_artifacts=len(artifacts)), indent=2))
