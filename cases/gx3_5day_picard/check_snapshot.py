"""Compare ordinary and GPU-control therm1 on the same archived step-20 therm1 input."""
import json
import os
from pathlib import Path
import pickle
import statistics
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
values[11] = tuple(sorted(dict(values[11], therm1_active_capacity=4096).items()))
functions = dict(baseline=_therm1_compiled, candidate=_therm1_gpu_control_compiled)
outputs, warmup = {}, {}
for mode, function in functions.items():
    started = time.perf_counter()
    outputs[mode] = jax.block_until_ready(function(*values))
    warmup[mode] = time.perf_counter() - started
    print("Warmup", mode, warmup[mode], flush=True)
checked, differences = 0, []
for group_index, (left, right) in enumerate(zip(jax.device_get(outputs["baseline"]), jax.device_get(outputs["candidate"]))):
    assert left.keys() == right.keys()
    for name in left:
        checked += 1
        x, y = left[name], right[name]
        if not np.array_equal(x, y, equal_nan=True):
            differences.append(dict(group=group_index, field=name,max_abs=float(np.nanmax(np.abs(x.astype(float)-y.astype(float))))))
        assert np.all(np.isfinite(y)), name
print("Fields", checked, "differences", differences, flush=True)
assert not differences, differences
samples = {mode: [] for mode in functions}
for repetition in range(44):
    for mode in (("baseline", "candidate") if repetition % 2 == 0 else ("candidate", "baseline")):
        started = time.perf_counter()
        jax.block_until_ready(functions[mode](*values))
        elapsed = time.perf_counter() - started
        if repetition >= 4:
            samples[mode].append(elapsed)
result = dict(fields=checked,differences=differences,warmup_seconds=warmup,samples_seconds=samples,
              median_seconds={key:statistics.median(value) for key,value in samples.items()},
              mean_seconds={key:statistics.mean(value) for key,value in samples.items()})
(experiment/"snapshot_check.json").write_text(json.dumps(result,indent=2))
print("Paired median",result["median_seconds"],flush=True)
