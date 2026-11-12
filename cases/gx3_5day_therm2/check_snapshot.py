"""Check therm2 batch guards on fixed inputs and alternating GPU microbenchmarks."""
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
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general.ice_step_mod import _therm2_columns_compiled

jax.config.update("jax_enable_x64", True)
if (experiment / "therm2_input.pkl").exists():
    with (experiment / "therm2_input.pkl").open("rb") as stream:
        fields, dt, hin_max, parameters, config, fsd = pickle.load(stream)
else:
    with zipfile.ZipFile(experiment / "archive/therm2_input.zip") as archive:
        with archive.open("therm2_input.pkl") as stream:
            fields, dt, hin_max, parameters, config, fsd = pickle.load(stream)
fields, hin_max, parameters, fsd = jax.tree.map(jnp.asarray, (fields, hin_max, parameters, fsd))
options = dict(config[2], therm2_rebin_guard=True)
guarded = (*config[:2], tuple(sorted(options.items())))
configs = (config, guarded)
warmup = []
for setting in configs:
    started = time.perf_counter()
    jax.block_until_ready(_therm2_columns_compiled(fields, dt, hin_max, parameters, setting, fsd))
    warmup.append(time.perf_counter() - started)
    print("Warmup", len(warmup) - 1, warmup[-1], flush=True)

checks = []
for scenario in ("step20", "no_ice", "open_water_freezing", "dense_ice", "category_crossings"):
    current = fields
    if scenario in ("no_ice", "open_water_freezing"):
        current = dict(fields)
        for name in ("aicen", "aicen_init", "vicen", "vicen_init", "vsnon", "aice"):
            current[name] = jnp.zeros_like(fields[name])
        current["aice0"] = jnp.ones_like(fields["aice0"])
        current["frzmlt"] = jnp.full_like(fields["frzmlt"], 100. if scenario == "open_water_freezing" else 0.)
    elif scenario in ("dense_ice", "category_crossings"):
        index = int(np.argmax(np.min(np.asarray(fields["aicen"]), axis=-1)))
        current = {name: jnp.broadcast_to(value[index], value.shape) for name, value in fields.items()}
        if scenario == "category_crossings":
            # Force upward and downward transfers in different columns.
            thickness = current["vicen"] / jnp.maximum(current["aicen"], parameters["puny"])
            thickness = thickness.at[::2, 0].set(hin_max[2] * 1.1)
            thickness = thickness.at[1::2, 2].set(hin_max[1] * 0.5)
            current["vicen"] = current["aicen"] * thickness
    results = [jax.device_get(_therm2_columns_compiled(current, dt, hin_max, parameters, setting, fsd))
               for setting in configs]
    differences = []
    leaves = list(zip(jax.tree.leaves(results[0]), jax.tree.leaves(results[1])))
    for index, (left, right) in enumerate(leaves):
        if not np.array_equal(left, right, equal_nan=True):
            differences.append(dict(leaf=index, count=int(np.count_nonzero(left != right)),
                                    max_abs=float(np.max(np.abs(left.astype(float) - right.astype(float))))))
    checks.append(dict(scenario=scenario, leaves=len(leaves), differences=differences))
    print("CHECK", checks[-1], flush=True)
samples = []
for repeat in range(40):
    pair = {}
    for mode in ((0, 1) if repeat % 2 == 0 else (1, 0)):
        started = time.perf_counter()
        jax.block_until_ready(_therm2_columns_compiled(fields, dt, hin_max, parameters, configs[mode], fsd))
        pair[str(mode)] = time.perf_counter() - started
    samples.append(pair)
report = dict(first_call_seconds=warmup, checks=checks, samples=samples,
              baseline_median_ms=statistics.median(item["0"] for item in samples) * 1000,
              candidate_median_ms=statistics.median(item["1"] for item in samples) * 1000,
              faster_pairs=sum(item["1"] < item["0"] for item in samples))
(experiment / "snapshot_check.json").write_text(json.dumps(report, indent=2))
print("MEDIANS", report["baseline_median_ms"], report["candidate_median_ms"], flush=True)
assert all(not check["differences"] for check in checks), "Candidate differs from baseline"
