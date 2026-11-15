"""Five-day ridging tracer comparison, preserving accepted runtime options."""
import argparse
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import threading
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("baseline", "candidate"))
parser.add_argument("label")
parser.add_argument("--detailed-timing", action="store_true")
args = parser.parse_args()
experiment = Path(__file__).resolve().parent
root = experiment.parent.parent
case = experiment / args.mode
case.mkdir(exist_ok=True)
template = experiment.parent / "gx3_5day_optimization/final"
for name in ("case.json", "ice_in", "run.py"):
    if name == "run.py" or not (case / name).exists():
        shutil.copy2(root / "configuration/scripts/run_case.py" if name == "run.py" else template / name,
                     case / name)
metadata_path = case / (args.label + ".json")
if metadata_path.exists():
    raise FileExistsError(metadata_path)
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0, str(root))
import jax
jax.config.update("jax_enable_x64", True)
from icepack.columnphysics import icepack_mechred as mushy
from reference import load_baseline, BASELINE, NAMES

if args.mode == "baseline":
    for name, function in load_baseline().items():
        setattr(mushy, name, function)

if args.label == "capture":
    import gzip
    import pickle
    from cicecore.cicedyn.general import ice_step_mod as step
    from cicecore.shared import ice_calendar
    original = step._ridge_columns_compiled

    @wraps(original)
    def capture(*values, **kwargs):
        path = experiment / "ridge_input.pkl.gz"
        if int(ice_calendar.istep1) == 20 and not path.exists():
            with gzip.open(path, "wb") as output:
                pickle.dump(jax.device_get(values), output)
        return original(*values, **kwargs)

    step._ridge_columns_compiled = capture

rebin_guard = True
gpu_control = False
source_files = sorted(root.glob("cicecore/**/*.py")) + sorted(root.glob("icepack/**/*.py"))
source_files += [root / "configuration/scripts/run_case.py", Path(__file__).resolve(), experiment / "reference.py"]
provenance = dict(
    solver_baseline_commit=BASELINE,
    baseline_overrides=list(NAMES) if args.mode == "baseline" else [],
    head=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
    source_sha256={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in source_files},
    namelist_sha256=hashlib.sha256((case / "ice_in").read_bytes()).hexdigest())
(case / (args.label + ".patch")).write_bytes(
    subprocess.check_output(["git", "-c", "core.safecrlf=false", "-C", str(root), "diff", "--binary", "HEAD",
                             "--", "icepack/columnphysics/icepack_mechred.py"]))
reference = json.loads((experiment.parent / "gx3_5day_gpu_diagnosis/capture.json").read_text())["output_sha256"]
logs_before = set(case.glob("cice.runlog.*"))
with (case / (args.label + "_gpu.csv")).open("w") as output:
    monitor = subprocess.Popen([
        "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw",
        "--format=csv,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)

    def collect_gpu():
        for line in monitor.stdout:
            stamp = "sample_monotonic" if line.startswith("timestamp,") else f"{time.perf_counter():.9f}"
            output.write(stamp + ", " + line)
            output.flush()

    collector = threading.Thread(target=collect_gpu)
    collector.start()
    try:
        sys.argv = [str(case / "run.py"), "--therm1-batch-size", "4096",
                    "--radiation-batch-size", "16384"]
        if gpu_control:
            sys.argv.append("--therm1-gpu-control-flow")
        if rebin_guard:
            sys.argv.append("--therm2-rebin-guard")
        if args.detailed_timing:
            sys.argv.append("--detailed-timing")
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        monitor.terminate()
        monitor.wait()
        collector.join()
metadata_path.write_text(json.dumps(dict(
    mode=args.mode, label=args.label, therm2_rebin_guard=rebin_guard, therm1_batch_size=4096, radiation_batch_size=16384,
    detailed=args.detailed_timing, therm1_gpu_control_flow=gpu_control,
    provenance=provenance,
    output_sha256={str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(case.rglob("*.nc"))},
    log=next(iter(set(case.glob("cice.runlog.*")) - logs_before)).name), indent=2))

assert json.loads(metadata_path.read_text())["output_sha256"] == reference, "Output differs from accepted version"
print("PASS 120-step output SHA-256 matches accepted version", flush=True)
