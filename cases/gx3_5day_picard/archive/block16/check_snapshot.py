"""Compare Picard blocks 8 and 16 on the same archived step-20 therm1 input."""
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
from cicecore.cicedyn.general.ice_step_mod import _therm1_compiled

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
inputs = {}
outputs = {}
warmup = {}
for capacity in (8, 16):
    inputs[capacity] = list(values)
    options = dict(values[11], therm1_active_capacity=4096, picard_block_size=capacity)
    inputs[capacity][11] = tuple(sorted(options.items()))
    started = time.perf_counter()
    outputs[capacity] = jax.block_until_ready(_therm1_compiled(*inputs[capacity]))
    warmup[capacity] = time.perf_counter() - started
    print("Warmup", capacity, warmup[capacity], flush=True)

checked = 0
differences = []
for group_index, (left, right) in enumerate(zip(jax.device_get(outputs[8]), jax.device_get(outputs[16]))):
    assert left.keys() == right.keys()
    for name in left:
        checked += 1
        x, y = left[name], right[name]
        if not np.array_equal(x, y, equal_nan=True):
            differences.append(dict(group=group_index, field=name,
                                    max_abs=float(np.nanmax(np.abs(x.astype(float)-y.astype(float))))))
        assert np.all(np.isfinite(y)), name
print("Fields", checked, "differences", differences, flush=True)
assert not differences, differences
samples = {8: [], 16: []}
for repetition in range(44):
    for capacity in ((8, 16) if repetition % 2 == 0 else (16, 8)):
        started = time.perf_counter()
        jax.block_until_ready(_therm1_compiled(*inputs[capacity]))
        elapsed = time.perf_counter() - started
        if repetition >= 4:
            samples[capacity].append(elapsed)
result = dict(fields=checked, differences=differences, warmup_seconds=warmup, samples_seconds=samples,
              median_seconds={key: statistics.median(value) for key, value in samples.items()},
              mean_seconds={key: statistics.mean(value) for key, value in samples.items()})
(experiment / "snapshot_check.json").write_text(json.dumps(result, indent=2))
print("Paired median", result["median_seconds"], flush=True)
