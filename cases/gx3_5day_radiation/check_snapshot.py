"""Compare real radiation fields, empty/night/dense cases and paired GPU times."""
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
from cicecore.cicedyn.general.ice_step_mod import _step_radiation_compiled

jax.config.update("jax_enable_x64", True)
if (experiment / "radiation_input.pkl").exists():
    with (experiment / "radiation_input.pkl").open("rb") as stream:
        values = list(pickle.load(stream))
else:
    with zipfile.ZipFile(experiment / "archive/radiation_input.zip") as archive:
        with archive.open("radiation_input.pkl") as stream:
            values = list(pickle.load(stream))
values[0] = jax.tree.map(jnp.asarray, values[0])
inputs = {}
outputs = {}
warmup = {}
for size in (0, 16384):
    inputs[size] = [*values[:5], size]
    started = time.perf_counter()
    outputs[size] = jax.block_until_ready(_step_radiation_compiled(*inputs[size]))
    warmup[size] = time.perf_counter() - started
    print("Warmup", size, warmup[size], flush=True)

checks = []
for scenario in ("step20", "no_ice", "night", "dense_ice"):
    if scenario != "step20":
        tree = dict(values[0])
        state = dict(tree["state"])
        ice = dict(state["ice_state"])
        flux = dict(state["ice_flux"])
        if scenario == "no_ice":
            ice["aicen"] = jnp.zeros_like(ice["aicen"])
        elif scenario == "night":
            for name in ("swvdr", "swvdf", "swidr", "swidf", "swuvrdr", "swuvrdf", "swpardr", "swpardf"):
                flux[name] = jnp.zeros_like(flux[name])
        else:
            grid_shape = ice["aicen"].shape[:2]
            concentration = np.asarray(ice["aicen"])
            valid = np.asarray(tree["constants"]["ice_grid"]["tmask"])
            score = np.where(valid, np.min(concentration, axis=-1), -1.)
            i, j = np.unravel_index(np.argmax(score), score.shape)
            assert score[i, j] > float(tree["parameters"]["icepack_parameters"]["puny"])
            # Replicate a real all-category ice column, preserving optical inputs.
            for name, value in ice.items():
                if value.ndim >= 2 and value.shape[:2] == grid_shape:
                    ice[name] = jnp.broadcast_to(value[i, j], value.shape)
        state["ice_state"], state["ice_flux"] = ice, flux
        tree["state"] = state
        for size in (0, 16384):
            outputs[size] = jax.block_until_ready(_step_radiation_compiled(tree, *values[1:5], size))
    fields = 0
    differences = []
    for group, (left, right) in enumerate(zip(jax.device_get(outputs[0]), jax.device_get(outputs[16384]))):
        assert left.keys() == right.keys()
        for name in left:
            fields += 1
            x, y = left[name], right[name]
            assert np.array_equal(np.isfinite(x), np.isfinite(y)), (scenario, name)
            if not np.array_equal(x, y, equal_nan=True):
                differences.append(dict(group=group, field=name,
                                        max_abs=float(np.nanmax(np.abs(x-y)))))
    checks.append(dict(scenario=scenario, fields=fields, differences=differences))
    print("CHECK", checks[-1], flush=True)

samples = {0: [], 16384: []}
for repetition in range(44):
    for size in ((0, 16384) if repetition % 2 == 0 else (16384, 0)):
        started = time.perf_counter()
        jax.block_until_ready(_step_radiation_compiled(*inputs[size]))
        elapsed = time.perf_counter() - started
        if repetition >= 4:
            samples[size].append(elapsed)
result = dict(checks=checks, warmup_seconds=warmup, samples_seconds=samples,
              median_seconds={key: statistics.median(value) for key, value in samples.items()},
              mean_seconds={key: statistics.mean(value) for key, value in samples.items()})
(experiment / "snapshot_check.json").write_text(json.dumps(result, indent=2))
print("Paired median", result["median_seconds"], flush=True)
assert all(not check["differences"] for check in checks)
