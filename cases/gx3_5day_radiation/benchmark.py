"""Isolated radiation trial with therm1 batching enabled in both modes."""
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

batch_size = 16384 if args.mode == "candidate" else 0
original = ice_step_mod._step_radiation_compiled
calls = 0
snapshot = None
active_inputs = []

def capture_radiation(*values, **kwargs):
    global calls, snapshot
    calls += 1
    bounds = dict(dict(values[1])["ice_domain_size"])["physical_bounds"]
    active_inputs.append((values[0]["state"]["ice_state"]["aicen"], bounds,
                          values[0]["parameters"]["icepack_parameters"]["puny"]))
    if args.capture and calls == 20:
        snapshot = values
    return original(*values, **kwargs)

ice_step_mod._step_radiation_compiled = capture_radiation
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
                    "--radiation-batch-size", str(batch_size)]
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
    active_counts.append(int((value[ilo:ihi+1, jlo:jhi+1] > puny).sum()))
metadata_path.write_text(json.dumps(dict(
    mode=args.mode, label=args.label, batch_size=batch_size, therm1_batch_size=4096,
    detailed=args.detailed_timing,
    active_counts=active_counts,
    output_sha256={str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(case.rglob("*.nc"))},
    log=next(iter(set(case.glob("cice.runlog.*")) - logs_before)).name), indent=2))
if snapshot is not None:
    with (experiment / "radiation_input.pkl").open("wb") as output:
        pickle.dump(jax.device_get(snapshot), output, protocol=5)
    print("Saved step 20 radiation input after model timing finished", flush=True)
