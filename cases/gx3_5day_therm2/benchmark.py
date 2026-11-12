"""Isolated therm2 trial with therm1 and radiation batching enabled in both modes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import runpy
import shutil
import subprocess
import sys
import threading
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("baseline", "candidate"))
parser.add_argument("label")
parser.add_argument("--capture", action="store_true")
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
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0, str(root))
import jax
from cicecore.cicedyn.general import ice_step_mod

rebin_guard = args.mode == "candidate"
original = ice_step_mod._therm2_columns_compiled
calls = 0
snapshot = None


def capture_therm2(*values, **kwargs):
    global calls, snapshot
    calls += 1

    if args.capture and calls == 20:
        snapshot = values
    return original(*values, **kwargs)

ice_step_mod._therm2_columns_compiled = capture_therm2
source_files = sorted(root.glob("cicecore/**/*.py")) + sorted(root.glob("icepack/**/*.py"))
source_files += [root / "configuration/scripts/run_case.py", Path(__file__).resolve()]
provenance = dict(
    head=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
    source_sha256={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in source_files},
    namelist_sha256=hashlib.sha256((case / "ice_in").read_bytes()).hexdigest())
(case / (args.label + ".patch")).write_bytes(
    subprocess.check_output(["git", "-C", str(root), "diff", "--binary", "HEAD"]))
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
    detailed=args.detailed_timing,
    provenance=provenance,
    output_sha256={str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(case.rglob("*.nc"))},
    log=next(iter(set(case.glob("cice.runlog.*")) - logs_before)).name), indent=2))
if snapshot is not None:
    with (experiment / "therm2_input.pkl").open("wb") as output:
        pickle.dump(jax.device_get(snapshot), output, protocol=5)
    print("Saved step 20 therm2 input after model timing finished", flush=True)
