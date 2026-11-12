"""Isolated therm1 trial; paths are relative to this experiment directory."""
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
    if not (case / name).exists():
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

ice_step_mod.THERM1_ACTIVE_CAPACITY = 4096 if args.mode == "candidate" else 0
original = ice_step_mod._therm1_compiled
calls = 0
snapshot = None
active_inputs = []

def capture_therm1(*values, **kwargs):
    global calls, snapshot
    calls += 1
    ilo, ihi, jlo, jhi = values[6]
    active_inputs.append((values[0]["aicen_init"], (ilo, ihi, jlo, jhi), values[13]["puny"]))
    if args.capture and calls == 20:
        snapshot = values
    return original(*values, **kwargs)

ice_step_mod._therm1_compiled = capture_therm1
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
        sys.argv = [str(case / "run.py"), "--therm1-batch-size", str(ice_step_mod.THERM1_ACTIVE_CAPACITY)]
        if args.detailed_timing:
            sys.argv.append("--detailed-timing")
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        monitor.terminate()
        monitor.wait()
        collector.join()
import numpy as np
active_counts = []
for value, bounds, puny in jax.device_get(active_inputs):
    ilo, ihi, jlo, jhi = bounds
    active_counts.append(int(np.any(value[ilo:ihi+1, jlo:jhi+1] > puny, axis=-1).sum()))
metadata_path.write_text(json.dumps(dict(
    mode=args.mode, label=args.label, capacity=ice_step_mod.THERM1_ACTIVE_CAPACITY,
    detailed=args.detailed_timing,
    active_counts=active_counts,
    output_sha256={str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(case.rglob("*.nc"))},
    log=next(iter(set(case.glob("cice.runlog.*")) - logs_before)).name), indent=2))
if snapshot is not None:
    with (experiment / "therm1_input.pkl").open("wb") as output:
        pickle.dump(jax.device_get(snapshot), output, protocol=5)
    print("Saved step 20 therm1 input after model timing finished", flush=True)
