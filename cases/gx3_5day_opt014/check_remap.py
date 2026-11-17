"""Validate and time a remap integral candidate on captured dynamic inputs."""
import argparse
import faulthandler
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

faulthandler.enable()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
args = parser.parse_args()
experiment = Path("cases/gx3_5day_opt014")
output = experiment / (args.label + ".json")
if output.exists():
    raise FileExistsError(output)
sys.path.insert(0, str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.dynamics import ice_transport_driver, ice_transport_remap
from reference import load_baseline

jax.config.update("jax_enable_x64", True)
with gzip.open(experiment / "baseline_capture/remap_step30.pkl.gz", "rb") as stream:
    values = list(pickle.load(stream))
runtime = jax.tree.map(jnp.asarray, tuple(values[:5]))
namespace = dict(ice_transport_remap.__dict__)
candidate_source = (experiment / "candidate_integrals.txt").read_text()
exec(compile(candidate_source, "candidate_integrals.txt", "exec"), namespace)
functions = {}
result = dict(candidate_sha256=hashlib.sha256(candidate_source.encode()).hexdigest(),
              preparation_seconds={}, measurements=[])
for mode, integral in (("baseline", load_baseline()), ("candidate", namespace["transport_integrals"])):
    ice_transport_remap.transport_integrals = integral
    ice_transport_driver._transport_remap.clear_cache()
    print("PREPARE", mode, flush=True)
    start = time.perf_counter()
    functions[mode] = jax.jit(lambda dynamic: ice_transport_driver._transport_remap(
        *dynamic, *values[5:])).lower(runtime).compile()
    jax.block_until_ready(functions[mode](runtime))
    result["preparation_seconds"][mode] = time.perf_counter() - start
    print("PREPARED", mode, result["preparation_seconds"][mode], flush=True)
output.write_text(json.dumps(result, indent=2))

for scenario in ("step30", "step50", "no_ice", "zero_velocity", "reverse_velocity", "step30_again"):
    step = 30 if scenario in ("step30", "step30_again") else 50
    with gzip.open(experiment / "baseline_capture" / f"remap_step{step}.pkl.gz", "rb") as stream:
        current = list(pickle.load(stream))
    assert current[5:] == values[5:]
    dynamic = list(jax.tree.map(jnp.asarray, tuple(current[:5])))
    if scenario == "no_ice":
        ice = dict(dynamic[0])
        for name in ("aicen", "vicen", "vsnon", "trcrn"):
            ice[name] = jnp.zeros_like(ice[name])
        ice["aice0"] = jnp.ones_like(ice["aice0"])
        dynamic[0] = ice
    elif scenario in ("zero_velocity", "reverse_velocity"):
        ice = dict(dynamic[0])
        for name in ("uvel", "vvel", "uvelE", "vvelN"):
            if name in ice:
                ice[name] = jnp.zeros_like(ice[name]) if scenario == "zero_velocity" else -ice[name]
        dynamic[0] = ice
    dynamic = tuple(dynamic)
    answers = []
    for mode, function in functions.items():
        print("CHECK", scenario, mode, flush=True)
        answers.append(jax.device_get(function(dynamic)))
    assert jax.tree.structure(answers[0]) == jax.tree.structure(answers[1])
    for left, right in zip(jax.tree.leaves(answers[0]), jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(left, right, err_msg=scenario)
        assert np.all(np.isfinite(right)), scenario
    samples = {mode: [] for mode in functions}
    for repeat in range(64):
        for mode in (("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")):
            start = time.perf_counter()
            jax.block_until_ready(functions[mode](dynamic))
            if repeat >= 4:
                samples[mode].append(time.perf_counter() - start)
    row = dict(scenario=scenario, equal_fields=len(jax.tree.leaves(answers[0])),
        samples_seconds=samples,
        median_ms={k: statistics.median(v) * 1000 for k, v in samples.items()},
        mean_ms={k: statistics.mean(v) * 1000 for k, v in samples.items()})
    result["measurements"].append(row)
    output.write_text(json.dumps(result, indent=2))
    print("PASS", scenario, row["median_ms"], flush=True)
