"""Compare fixed batch capacities on step 30 and 50 inputs."""
import argparse
import gzip
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("module", choices=("therm1", "radiation"))
parser.add_argument("candidate", type=int)
args = parser.parse_args()
root = Path.cwd()
experiment = Path("cases/gx3_5day_opt010")
result_path = experiment / f"{args.module}_{args.candidate}.json"
if result_path.exists():
    raise FileExistsError(result_path)
sys.path.insert(0, str(root))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(root / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod
jax.config.update("jax_enable_x64", True)
baseline = 4096 if args.module == "therm1" else 16384
result = dict(module=args.module, baseline=baseline, candidate=args.candidate, steps=[])
for step in (30, 50):
    with gzip.open(experiment / "baseline_capture" / f"{args.module}_step{step}.pkl.gz", "rb") as stream:
        values = list(pickle.load(stream))
    if args.module == "therm1":
        for index in (0, 1, 2, 3, 4, 5, 13):
            values[index] = jax.tree.map(jnp.asarray, values[index])
        function = ice_step_mod._therm1_compiled
        ice = values[0]["aicen_init"]
        bounds = values[6]
        threshold = values[13]["puny"]
        active = jnp.any(ice > threshold, axis=-1)
    else:
        values[0] = jax.tree.map(jnp.asarray, values[0])
        function = ice_step_mod._step_radiation_compiled
        ice = values[0]["state"]["ice_state"]["aicen"]
        bounds = dict(values[1])["ice_domain_size"]
        bounds = dict(bounds)["physical_bounds"]
        threshold = values[0]["parameters"]["icepack_parameters"]["puny"]
        active = ice > threshold
    ilo, ihi, jlo, jhi = bounds
    active_count = int(jnp.count_nonzero(active[ilo:ihi+1, jlo:jhi+1]))
    inputs, outputs, preparation = {}, {}, {}
    for size in (baseline, args.candidate):
        inputs[size] = list(values)
        if args.module == "therm1":
            inputs[size][11] = tuple(sorted(dict(values[11], therm1_active_capacity=size).items()))
        else:
            inputs[size][5] = size
        start = time.perf_counter()
        outputs[size] = jax.block_until_ready(function(*inputs[size]))
        preparation[size] = time.perf_counter() - start
        print("Prepared", args.module, step, size, preparation[size], flush=True)
    left = jax.device_get(outputs[baseline])
    right = jax.device_get(outputs[args.candidate])
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        np.testing.assert_array_equal(x, y)
        assert np.all(np.isfinite(y))
    samples = {size: [] for size in inputs}
    for repeat in range(44):
        for size in ((baseline, args.candidate) if repeat % 2 == 0 else (args.candidate, baseline)):
            started = time.perf_counter()
            jax.block_until_ready(function(*inputs[size]))
            elapsed = time.perf_counter() - started
            if repeat >= 4:
                samples[size].append(elapsed)
    row = dict(step=step, active_count=active_count, equal_fields=len(jax.tree.leaves(left)),
               preparation_seconds=preparation, samples_seconds=samples,
               median_ms={k: statistics.median(v)*1000 for k,v in samples.items()},
               mean_ms={k: statistics.mean(v)*1000 for k,v in samples.items()})
    result["steps"].append(row)
    result_path.write_text(json.dumps(result, indent=2))
    print("Result", step, row["median_ms"], row["mean_ms"], flush=True)

# Exercise multiple active batches and the empty path using the final snapshot.
scenarios = {}
if args.module == "therm1":
    shape = values[0]["aice"].shape
    score = np.asarray(values[0]["aice"])[ilo:ihi+1, jlo:jhi+1]
    i, j = np.unravel_index(np.argmax(score), score.shape)
    i, j = i + ilo, j + jlo
    empty, dense = list(values), list(values)
    empty[0] = dict(values[0])
    for name in ("aice", "aicen", "aicen_init", "vice", "vicen", "vicen_init", "vsno", "vsnon", "vsnon_init"):
        empty[0][name] = jnp.zeros_like(values[0][name])
    for group in (0, 1, 2, 3, 4):
        dense[group] = {name: jnp.broadcast_to(value[i,j], value.shape)
                        if value.ndim >= 2 and value.shape[:2] == shape else value
                        for name, value in values[group].items()}
    scenarios = dict(no_ice=empty, dense_ice=dense, original=list(values))
else:
    tree = values[0]
    ice_fields = tree["state"]["ice_state"]
    shape = ice_fields["aicen"].shape[:2]
    valid = np.asarray(tree["constants"]["ice_grid"]["tmask"])
    score = np.where(valid, np.min(np.asarray(ice_fields["aicen"]), axis=-1), -1.)
    i,j = np.unravel_index(np.argmax(score), score.shape)
    assert score[i,j] > float(threshold)
    for scenario in ("no_ice", "night", "dense_ice", "original"):
        state = dict(tree["state"])
        ice_fields = dict(state["ice_state"])
        flux = dict(state["ice_flux"])
        if scenario == "no_ice":
            ice_fields["aicen"] = jnp.zeros_like(ice_fields["aicen"])
        elif scenario == "night":
            for name in ("swvdr", "swvdf", "swidr", "swidf", "swuvrdr", "swuvrdf", "swpardr", "swpardf"):
                flux[name] = jnp.zeros_like(flux[name])
        elif scenario == "dense_ice":
            ice_fields = {name: jnp.broadcast_to(value[i,j], value.shape)
                          if value.ndim >= 2 and value.shape[:2] == shape else value
                          for name,value in ice_fields.items()}
        state["ice_state"], state["ice_flux"] = ice_fields, flux
        scenarios[scenario] = [dict(tree, state=state), *values[1:]]
result["boundary_checks"] = []
for scenario, data in scenarios.items():
    answers = []
    for size in (baseline, args.candidate):
        data = list(data)
        if args.module == "therm1":
            data[11] = tuple(sorted(dict(data[11], therm1_active_capacity=size).items()))
        else:
            data[5] = size
        answers.append(jax.device_get(function(*data)))
    for x,y in zip(jax.tree.leaves(answers[0]), jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(x,y)
        assert np.all(np.isfinite(y))
    result["boundary_checks"].append(dict(scenario=scenario, equal_fields=len(jax.tree.leaves(answers[0]))))
    print("PASS",scenario,flush=True)
result_path.write_text(json.dumps(result, indent=2))
