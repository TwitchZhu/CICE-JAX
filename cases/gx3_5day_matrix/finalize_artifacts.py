"""Archive the rejected candidate and restore only the verified experiment source."""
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
record = json.loads((experiment / "snapshot_check.json").read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == record["candidate_sha256"]
verification = json.loads((experiment / "verification.json").read_text())
assert verification["completed_runs"] == 6 and verification["output_sha256_equal"]
assert "OK" in (experiment / "tests.console").read_text()
assert "OK" in (experiment / "rebin.console").read_text()
assert (experiment / "picard_distribution.json").is_file()
final_path = experiment / "final_state.json"
if final_path.exists():
    raise FileExistsError(final_path)

patch = subprocess.check_output(["git", "-c", "core.safecrlf=false", "-C", str(root), "diff", "--binary",
                                 "09f255c", "--", "icepack/columnphysics/icepack_therm_mushy.py"])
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
original = subprocess.check_output(["git", "-C", str(root), "show",
                                    "09f255c:icepack/columnphysics/icepack_therm_mushy.py"])
source.write_bytes(original)
assert source.read_bytes() == original
state = dict(decision="rejected; model restored to baseline", baseline_commit="09f255c",
             candidate_source_sha256=record["candidate_sha256"],
             candidate_patch_sha256=hashlib.sha256(patch).hexdigest(),
             restored_source_sha256=hashlib.sha256(original).hexdigest(),
             generated_launchers_removed=True, pushed=False)
final_path.write_text(json.dumps(state, indent=2))
print(json.dumps(state, indent=2))
