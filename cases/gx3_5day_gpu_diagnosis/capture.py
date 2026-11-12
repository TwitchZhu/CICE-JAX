"""Capture ordinary steps 20-40 without changing model synchronization or physics."""
import ctypes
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

experiment = Path(__file__).resolve().parent
root = experiment.parent.parent
case = experiment / "run"
case.mkdir(exist_ok=True)
if list(case.glob("cice.runlog.*")):
    raise FileExistsError("This diagnostic case already contains a run")
template = experiment.parent / "gx3_5day_optimization/final"
for name in ("case.json", "ice_in", "run.py"):
    shutil.copy2(root / "configuration/scripts/run_case.py" if name == "run.py" else template / name,
                 case / name)
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0, str(root))
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from cicecore.cicedyn.general import ice_step_mod, ice_forcing
from cicecore.cicedyn.analysis import ice_history, ice_diagnostics
from cicecore.cicedyn.infrastructure.comm.serial import ice_timers
from cicecore.drivers.standalone.cice import CICE_RunMod
from cicecore.shared import ice_calendar

cuda = ctypes.CDLL("libcuda.so.1")
active = False
step_range = None
forcing_range = None
host_calls = []
anchors = []
profile_dir = experiment / "profile"
options = jax.profiler.ProfileOptions()
options.host_tracer_level = 3
options.python_tracer_level = 0
options.raise_error_on_start_failure = True


@jax.jit
def clock_probe(values):
    return values * values + 1.


probe_input = jnp.ones((1024, 1024), dtype=jnp.float32)
jax.block_until_ready(clock_probe(probe_input))


def calibrate(position):
    for repeat in range(3):
        assert cuda.cuCtxSynchronize() == 0
        with jax.profiler.TraceAnnotation("clock_calibration", position=position, repeat=repeat):
            before = time.perf_counter_ns()
            jax.block_until_ready(clock_probe(probe_input))
            assert cuda.cuCtxSynchronize() == 0
            after = time.perf_counter_ns()
        anchors.append(dict(position=position, repeat=repeat, start_ns=before, end_ns=after))


def traced(name, function):
    @wraps(function)
    def call(*args, **kwargs):
        if not active:
            return function(*args, **kwargs)
        started = time.perf_counter_ns()
        cpu_started = time.thread_time_ns()
        with jax.profiler.TraceAnnotation("host:" + name, step=int(ice_calendar.istep1)):
            result = function(*args, **kwargs)
        host_calls.append(dict(name=name, step=int(ice_calendar.istep1),
                               start_ns=started, end_ns=time.perf_counter_ns(),
                               thread_cpu_ns=time.thread_time_ns() - cpu_started))
        return result
    return call


for name in ("step_therm1", "step_therm2", "step_dyn_horiz", "step_dyn_ridge",
             "step_radiation", "prep_radiation", "biogeochemistry"):
    setattr(ice_step_mod, name, traced(name, getattr(ice_step_mod, name)))
CICE_RunMod.ice_step = traced("physics", CICE_RunMod.ice_step)
ice_history.accum_hist = traced("history", ice_history.accum_hist)
ice_diagnostics.runtime_diags = traced("diagnostics_log", ice_diagnostics.runtime_diags)
ice_forcing.get_forcing_ocn = traced("forcing_ocn", ice_forcing.get_forcing_ocn)
jax.device_get = traced("device_get", jax.device_get)
original_forcing = ice_forcing.get_forcing_atmo


def forcing(*args, **kwargs):
    global step_range, forcing_range
    if active:
        step_range = jax.profiler.TraceAnnotation("model_step", step=int(ice_calendar.istep1))
        step_range.__enter__()
        forcing_range = jax.profiler.TraceAnnotation("host:forcing", step=int(ice_calendar.istep1))
        forcing_range.__enter__()
    return original_forcing(*args, **kwargs)


ice_forcing.get_forcing_atmo = forcing
original_record = ice_timers.record_stage


def record(timing, name, started, ready=None, emit=True):
    global active, step_range, forcing_range
    if name == "input_sync" and timing is not None and timing["step"] == 20:
        jax.profiler.start_trace(str(profile_dir), create_perfetto_trace=False, profiler_options=options)
        calibrate("start")
        active = True
        step_range = jax.profiler.TraceAnnotation("model_step", step=20)
        step_range.__enter__()
    measured = timing is not None and not (
        name.startswith("physics.") and name != "physics.horizontal.evp"
        and not timing.get("detailed_physics", True))
    if active and measured:
        with jax.profiler.TraceAnnotation("record:" + name, step=timing["step"]):
            result = original_record(timing, name, started, ready, emit)
    else:
        result = original_record(timing, name, started, ready, emit)
    if active and name == "forcing" and forcing_range is not None:
        forcing_range.__exit__(None, None, None)
        forcing_range = None
    return result


ice_timers.record_stage = record
original_print = ice_timers.print_step_timing


def finish_step(timing):
    global active, step_range
    original_print(timing)
    if active:
        step_range.__exit__(None, None, None)
        step_range = None
        if timing["step"] == 40:
            active = False
            calibrate("end")
            jax.profiler.stop_trace()


ice_timers.print_step_timing = finish_step
source_files = sorted(root.glob("cicecore/**/*.py")) + sorted(root.glob("icepack/**/*.py"))
source_files += [root / "configuration/scripts/run_case.py", Path(__file__).resolve()]
metadata = dict(head=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
                source_sha256={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in source_files},
                namelist_sha256=hashlib.sha256((case / "ice_in").read_bytes()).hexdigest(),
                capture_steps=[20,40], analysis_steps=[21,39],
                host_tracer_level=3, python_tracer_level=0,
                detailed_physics_steps=list(range(1,8)))
(experiment / "source.patch").write_bytes(subprocess.check_output(["git", "-C", str(root), "diff", "--binary", "HEAD"]))
with (experiment / "gpu_samples.csv").open("w") as output:
    monitor = subprocess.Popen([
        "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,pstate",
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
                    "--radiation-batch-size", "16384", "--therm2-rebin-guard"]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        monitor.terminate()
        monitor.wait()
        collector.join()
metadata["host_calls"] = host_calls
metadata["clock_anchors"] = anchors
metadata["log"] = next(case.glob("cice.runlog.*")).name
metadata["output_sha256"] = {str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted(case.rglob("*.nc"))}
(experiment / "capture.json").write_text(json.dumps(metadata, indent=2))
print("Diagnostic capture complete", flush=True)
