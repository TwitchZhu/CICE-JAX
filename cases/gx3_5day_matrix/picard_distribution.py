"""Collect the existing Picard counters on the archived real step-20 input."""
import json
import os
from pathlib import Path
import pickle
import sys
import time
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parents[1]))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod as step
from icepack.columnphysics import icepack_therm_vertical as vertical

jax.config.update("jax_enable_x64", True)
with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
    with archive.open("therm1_input.pkl") as stream:
        values = list(pickle.load(stream))
for index in (0, 1, 2, 3, 4, 5, 13):
    values[index] = jax.tree.map(jnp.asarray, values[index])
options = dict(values[11], therm1_active_capacity=4096, profile_picard=True)
fields, valid = step._therm1_prepare(
    *values[:11], bool(options["snwgrain"]), bool(options["picard_batch_stop"]), values[12])
start = time.perf_counter()
advanced, failed, warning = jax.block_until_ready(vertical.icepack_step_therm1_batch(
    values[14], values[15], fields, options, values[13]))
elapsed = time.perf_counter() - start
iterations = np.asarray(advanced["picard_iterations"])
active = np.asarray(valid)[:, None] & (np.asarray(fields["aicen_init"]) > float(values[13]["puny"]))
rows = []
for category in range(active.shape[1]):
    for attempt in range(2):
        nit = iterations[:, category, attempt, 0]
        use = active[:, category] & (nit > 0)
        numbers, counts = np.unique(nit[use], return_counts=True)
        rows.append(dict(category=category+1, attempt=attempt+1, columns=int(use.sum()),
                         maximum=int(nit[use].max()) if use.any() else 0,
                         mean=float(nit[use].mean()) if use.any() else 0,
                         histogram={str(int(n)): int(c) for n, c in zip(numbers, counts)},
                         unconverged=int(np.sum(use & (iterations[:, category, attempt, 1] == 0)))))
result = dict(input="archived step20", preparation_and_execution_seconds=elapsed,
              valid_cells=int(np.asarray(valid).sum()), active_cells=int(active.any(axis=1).sum()),
              active_categories=int(active.sum()), rows=rows,
              failed_valid_cells=int(np.sum(np.asarray(failed) & np.asarray(valid))),
              note="Separate counter-enabled diagnostic; elapsed time is not production therm1 timing.")
(experiment / "picard_distribution.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
