"""OPT-014: fresh five-day cases, with performance measured over steps 31-60."""
import argparse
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
parser.add_argument("label")
parser.add_argument("--baseline", action="store_true")
parser.add_argument("--detailed", action="store_true")
parser.add_argument("--capture", action="store_true")
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()
root = Path.cwd()
experiment = Path("cases/gx3_5day_opt014")
case = experiment / args.label
case.mkdir(exist_ok=False)
template = Path("cases/archive/optimization/gx3_5day_optimization/final")
for name in ("case.json", "ice_in"):
    shutil.copy2(template / name, case / name)
shutil.copy2("configuration/scripts/run_case.py", case / "run.py")
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(root / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0, str(root))
import jax
import jaxlib
jax.config.update("jax_enable_x64", True)
if args.baseline:
    from cicecore.cicedyn.general import ice_step_mod
    from reference import load_baseline
    from cicecore.cicedyn.dynamics import ice_transport_remap
    ice_transport_remap.transport_integrals = load_baseline()

metadata = dict(options=vars(args), head=subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True).strip(), jax=jax.__version__, jaxlib=jaxlib.__version__,
    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True),
    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for folder in ("cicecore", "icepack") for p in sorted(Path(folder).rglob("*.py"))},
    namelist_sha256=hashlib.sha256((case / "ice_in").read_bytes()).hexdigest())
metadata["experiment_sha256"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (experiment/"benchmark.py", experiment/"reference.py", experiment/"baseline_integrals.txt",
              Path("configuration/scripts/run_case.py"))}
(case / "source.patch").write_bytes(subprocess.check_output(
    ["git", "-c", "core.safecrlf=false", "diff", "HEAD", "--", "cicecore", "icepack", "configuration/scripts/run_case.py"]))
(case / "metadata.json").write_text(json.dumps(metadata, indent=2))
if args.detailed or args.profile:
    from cicecore.drivers.standalone.cice import CICE
    original_model = CICE.icemodel
    def model(*positional, **keywords):
        if args.detailed:
            keywords["detailed_physics_steps"] = tuple(range(1, 8)) + tuple(range(31, 61))
        if args.profile:
            keywords["profile_dir"] = Path("profile")
            keywords["profile_steps"] = (31, 60)
        return original_model(*positional, **keywords)
    CICE.icemodel = model

if args.capture:
    import gzip
    import pickle
    from cicecore.shared import ice_calendar
    from cicecore.cicedyn.dynamics import ice_transport_driver
    original_remap = ice_transport_driver._transport_remap
    def capture_remap(*values):
        if int(ice_calendar.istep1) in (30, 50):
            with gzip.open(f"remap_step{ice_calendar.istep1}.pkl.gz", "wb") as stream:
                pickle.dump(jax.device_get(values), stream)
        return original_remap(*values)
    ice_transport_driver._transport_remap = capture_remap

with (case / "gpu.csv").open("w") as output:
    monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu",
                                "--format=csv,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
    def collect():
        for line in monitor.stdout:
            stamp = "sample_monotonic" if line.startswith("timestamp,") else f"{time.perf_counter():.9f}"
            output.write(stamp + ", " + line)
            output.flush()
    collector = threading.Thread(target=collect)
    collector.start()
    try:
        sys.argv = [str(case / "run.py"), "--therm1-batch-size", "4096",
                    "--radiation-batch-size", "16384", "--therm2-rebin-guard"]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        monitor.terminate()
        monitor.wait()
        collector.join()
        os.chdir(root)
metadata["log"] = next(case.glob("cice.runlog.*")).name
metadata["output_sha256"] = {str(p.relative_to(case)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(case.rglob("*.nc"))}
(case / "metadata.json").write_text(json.dumps(metadata, indent=2))
subprocess.run([sys.executable, "configuration/scripts/summarize_timing.py", str(case / metadata["log"]),
                "--gpu-samples", str(case / "gpu.csv"), "--output", str(case / "timing")], check=True)
print("Completed", args.label, flush=True)
