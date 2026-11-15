"""Archive large compiler artifacts and record this round's explicit decision."""
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

experiment = Path(__file__).resolve().parent
root = experiment.parents[1]
source = root / "icepack/columnphysics/icepack_therm_mushy.py"
snapshot = json.loads((experiment / "snapshot_check.json").read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == snapshot["candidate_sha256"]
verification = json.loads((experiment / "verification.json").read_text())
assert verification["completed_runs"] >= 7 and verification["output_sha256_equal"]
assert verification["regression_tests_passed"] == 34
if (experiment / "final_state.json").exists():
    raise FileExistsError(experiment / "final_state.json")
patch = subprocess.check_output(["git", "-c", "core.safecrlf=false", "-C", str(root), "diff", "--binary",
                                 "4454fee", "--", "icepack/columnphysics/icepack_therm_mushy.py"])
assert patch
(experiment / "candidate.patch").write_bytes(patch)
archive = experiment / "archive"
archive.mkdir(exist_ok=True)
manifest = []
for name in ("baseline.hlo.txt", "candidate.hlo.txt"):
    path = experiment / name
    data = path.read_bytes()
    target = archive / (name + ".gz")
    with gzip.open(target, "wb", compresslevel=6) as stream:
        stream.write(data)
    with gzip.open(target, "rb") as stream:
        assert hashlib.sha256(stream.read()).digest() == hashlib.sha256(data).digest()
    manifest.append(dict(path=str(target.relative_to(experiment)), bytes=target.stat().st_size,
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         uncompressed_bytes=len(data), uncompressed_sha256=hashlib.sha256(data).hexdigest()))
    path.unlink()
for path in sorted((experiment / "profiles").rglob("*")):
    if path.is_file():
        manifest.append(dict(path=str(path.relative_to(experiment)), bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(experiment / "local_artifacts.json").write_text(json.dumps(manifest, indent=2))
environment = dict(platform=platform.platform(), python=platform.python_version(),
                   packages={name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
                   gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                                "--format=csv,noheader"], text=True).strip())
(experiment / "environment.json").write_text(json.dumps(environment, indent=2))
for mode in ("baseline", "candidate"):
    launcher = experiment / mode / "run.py"
    assert launcher.read_bytes() == (root / "configuration/scripts/run_case.py").read_bytes()
    launcher.unlink()
rejected = "--reject" in sys.argv
if rejected:
    original = subprocess.check_output(["git", "-C", str(root), "show",
                                        "4454fee:icepack/columnphysics/icepack_therm_mushy.py"])
    source.write_bytes(original)
state = dict(decision="rejected; baseline restored" if rejected else "retained in model",
             baseline_commit="4454fee", candidate_source_sha256=snapshot["candidate_sha256"],
             final_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             candidate_patch_sha256=hashlib.sha256(patch).hexdigest(),
             generated_launchers_removed=True, pushed=False)
(experiment / "final_state.json").write_text(json.dumps(state, indent=2))
print(json.dumps(state, indent=2))
