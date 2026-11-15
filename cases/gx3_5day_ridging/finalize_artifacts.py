"""Archive local compiler evidence and record the explicitly selected outcome."""
import argparse
import difflib
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--decision", choices=("retain", "reject"), required=True)
args = parser.parse_args()
experiment = Path(__file__).resolve().parent
root = experiment.parents[1]
source_path = "icepack/columnphysics/icepack_mechred.py"
source = root / source_path
verification = json.loads((experiment / "verification.json").read_text())
snapshot = json.loads((experiment / "snapshot_check.json").read_text())
assert verification["completed_runs"] == 8 and verification["regression_tests_passed"] == 34
assert snapshot["candidate_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
if (experiment / "final_state.json").exists():
    raise FileExistsError(experiment / "final_state.json")
patch = subprocess.check_output(["git", "-c", "core.safecrlf=false", "-C", str(root), "diff", "--binary",
                                 "629eaa4", "--", source_path])
assert patch
(experiment / "candidate.patch").write_bytes(patch)
initial_source = source.read_bytes().replace(
    b"atrcrn[it] + work.astype(atrcrn[it].dtype)", b"atrcrn[it] + work").replace(
    b"recovered[it] = value.astype(trcrn.dtype)", b"recovered[it] = value").replace(
    b"jnp.where(\n                vsnon <= 0.0, parameters[\"rhosnew\"], recovered[slot]).astype(trcrn.dtype)",
    b"jnp.where(vsnon <= 0.0, parameters[\"rhosnew\"], recovered[slot])").replace(
    b"jnp.where(vsnon <= 0.0, default, recovered[slot]).astype(trcrn.dtype)",
    b"jnp.where(vsnon <= 0.0, default, recovered[slot])")
initial_snapshot = json.loads((experiment / "row_layout_initial/snapshot_check.json").read_text())
assert hashlib.sha256(initial_source).hexdigest() == initial_snapshot["candidate_sha256"]
original = subprocess.check_output(["git", "-C", str(root), "show", "629eaa4:" + source_path])
initial_patch = "".join(difflib.unified_diff(original.decode().splitlines(keepends=True),
                                          initial_source.decode().splitlines(keepends=True),
                                          fromfile="a/" + source_path, tofile="b/" + source_path))
(experiment / "row_layout_initial/candidate.patch").write_text(initial_patch)
archive = experiment / "archive"
archive.mkdir(exist_ok=True)
manifest = []
for path in sorted(experiment.rglob("*.hlo.txt")):
    data = path.read_bytes()
    target = archive / (str(path.relative_to(experiment)) + ".gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wb") as stream:
        stream.write(data)
    with gzip.open(target, "rb") as stream:
        assert hashlib.sha256(stream.read()).digest() == hashlib.sha256(data).digest()
    manifest.append(dict(path=str(target.relative_to(experiment)), bytes=target.stat().st_size,
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         uncompressed_bytes=len(data), uncompressed_sha256=hashlib.sha256(data).hexdigest()))
    path.unlink()
for mode in ("baseline", "candidate"):
    launcher = experiment / mode / "run.py"
    assert launcher.read_bytes() == (root / "configuration/scripts/run_case.py").read_bytes()
    launcher.unlink()
profile_files = [path for path in experiment.rglob("*") if "profiles" in path.parts]
for path in [experiment / "ridge_input.pkl.gz", *sorted(profile_files)]:
    if path.is_file():
        manifest.append(dict(path=str(path.relative_to(experiment)), bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(experiment / "local_artifacts.json").write_text(json.dumps(manifest, indent=2))
(experiment / "environment.json").write_text(json.dumps(dict(
    platform=platform.platform(), python=platform.python_version(),
    packages={name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv,noheader"], text=True).strip()), indent=2))
if args.decision == "reject":
    source.write_bytes(subprocess.check_output(["git", "-C", str(root), "show", "629eaa4:" + source_path]))
state = dict(decision=args.decision, baseline_commit="629eaa4",
             candidate_source_sha256=snapshot["candidate_sha256"],
             final_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             candidate_patch_sha256=hashlib.sha256(patch).hexdigest(),
             generated_launchers_removed=True, pushed=False)
(experiment / "final_state.json").write_text(json.dumps(state, indent=2))
print(json.dumps(state, indent=2))
