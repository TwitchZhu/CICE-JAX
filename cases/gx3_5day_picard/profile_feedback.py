"""Compare Picard blocks 8 and 16 on the same archived step-20 therm1 input."""
import json
import os
from pathlib import Path
import pickle
import gzip
from collections import Counter
import sys
import time
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parent.parent))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general.ice_step_mod import _therm1_compiled, _therm1_gpu_control_compiled

jax.config.update("jax_enable_x64", True)
if (experiment / "therm1_input.pkl").exists():
    with (experiment / "therm1_input.pkl").open("rb") as stream:
        values = list(pickle.load(stream))
else:
    with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
        with archive.open("therm1_input.pkl") as stream:
            values = list(pickle.load(stream))
for index in (0, 1, 2, 3, 4, 5, 13):
    values[index] = jax.tree.map(jnp.asarray, values[index])
results = []
options = jax.profiler.ProfileOptions()
options.host_tracer_level = 3
options.python_tracer_level = 0
options.raise_error_on_start_failure = True
primer_values = list(values)
primer_values[11] = tuple(sorted(dict(values[11], therm1_active_capacity=4096).items()))
jax.block_until_ready(_therm1_compiled(*primer_values))
primer = experiment / "profiles/gpu_control_checked_primer"
if primer.exists():
    raise FileExistsError(primer)
with jax.profiler.trace(str(primer), profiler_options=options):
    jax.block_until_ready(jnp.arange(4096, dtype=jnp.float64) + 1.)
for mode, function in (("baseline", _therm1_compiled), ("candidate", _therm1_gpu_control_compiled)):
    arguments = list(values)
    arguments[11] = tuple(sorted(dict(values[11], therm1_active_capacity=4096).items()))
    jax.block_until_ready(function(*arguments))
    folder = experiment / "profiles" / ("gpu_control_checked_" + mode)
    if folder.exists():
        raise FileExistsError(folder)
    with jax.profiler.trace(str(folder), profiler_options=options):
        for repeat in range(5):
            with jax.profiler.TraceAnnotation("therm1_feedback", mode=mode, repeat=repeat):
                jax.block_until_ready(function(*arguments))
    events = json.load(gzip.open(next(folder.glob("plugins/profile/*/*.trace.json.gz"))))["traceEvents"]
    gpu_pids = {e["pid"] for e in events if e.get("name")=="process_name" and "/device:GPU:" in e["args"]["name"]}
    gpu = [e for e in events if e.get("ph")=="X" and e["pid"] in gpu_pids]
    host = [e for e in events if e.get("ph")=="X" and e["pid"] not in gpu_pids]
    assert gpu, "GPU capture missing; this is not a zero-event result"
    counts = Counter(e["name"] for e in gpu if "memcpy_details" in e.get("args",{}))
    kernel_count = sum("memcpy_details" not in e.get("args",{}) for e in gpu)
    row = dict(mode=mode, calls=5, kernels_per_call=kernel_count/5,
               device_copies_per_call={key:value/5 for key,value in counts.items()},
               stream_sync_per_call=sum(e["name"]=="cuStreamSynchronize" for e in host)/5,
               trace=str(next(folder.glob("plugins/profile/*/*.trace.json.gz")).relative_to(experiment)))
    results.append(row)
    print(row, flush=True)
(experiment/"feedback.json").write_text(json.dumps(results,indent=2))
