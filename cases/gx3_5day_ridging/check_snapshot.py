"""Compare compiled ridging on a recorded model input and category edge cases."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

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
from icepack.columnphysics import icepack_mechred as mechred
from reference import load_baseline, NAMES, SOURCE, ROOT, BASELINE

jax.config.update("jax_enable_x64", True)
with gzip.open(experiment / "ridge_input.pkl.gz", "rb") as stream:
    values = pickle.load(stream)
runtime = jax.tree.map(jnp.asarray, values[:5])
config = values[5]
functions, preparation, outputs = {}, {}, {}
implementations = dict(baseline=load_baseline(), candidate={name: getattr(mechred, name) for name in NAMES})
for mode, replacements in implementations.items():
    for name, function in replacements.items():
        setattr(mechred, name, function)
    jax.clear_caches()
    start = time.perf_counter()
    lowered = jax.jit(lambda dynamic: step._ridge_columns_compiled(*dynamic, config)).lower(runtime)
    lowering = time.perf_counter() - start
    start = time.perf_counter()
    functions[mode] = lowered.compile()
    compilation = time.perf_counter() - start
    start = time.perf_counter()
    outputs[mode] = jax.block_until_ready(functions[mode](runtime))
    preparation[mode] = dict(lowering=lowering, compile_or_load=compilation,
                             first_execution=time.perf_counter()-start)
    (experiment / (mode + ".hlo.txt")).write_text(functions[mode].as_text())
    print(mode, preparation[mode], flush=True)

checks = []
scenarios = {"step20": runtime}
for name in ("open_water", "no_snow", "compressed"):
    fields = dict(runtime[0])
    if name == "open_water":
        for field in ("aicen", "vicen", "vsnon", "aice", "rdg_conv", "rdg_shear"):
            fields[field] = jnp.zeros_like(fields[field])
        fields["aice0"] = jnp.ones_like(fields["aice0"])
    elif name == "no_snow":
        fields["vsnon"] = jnp.zeros_like(fields["vsnon"])
    else:
        for field in ("aicen", "vicen", "vsnon"):
            fields[field] = fields[field] * 1.1
    scenarios[name] = (fields, *runtime[1:])
for name in ("step20", "open_water", "no_snow", "compressed", "step20"):
    result = {mode: jax.device_get(function(scenarios[name])) for mode, function in functions.items()}
    for x, y in zip(jax.tree.leaves(result["baseline"]), jax.tree.leaves(result["candidate"])):
        np.testing.assert_array_equal(x, y)
        assert np.all(np.isfinite(y))
    checks.append(dict(scenario=name, fields=len(jax.tree.leaves(result["candidate"])),
                       equal=True, finite=True, failures=int(np.count_nonzero(result["candidate"][1]))))
samples = {mode: [] for mode in functions}
for repeat in range(44):
    for mode in (("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")):
        start = time.perf_counter()
        jax.block_until_ready(functions[mode](runtime))
        elapsed = time.perf_counter() - start
        if repeat >= 4:
            samples[mode].append(elapsed)
result = dict(baseline_commit=BASELINE,
              candidate_sha256=hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
              input_sha256=hashlib.sha256((experiment / "ridge_input.pkl.gz").read_bytes()).hexdigest(),
              checks=checks, preparation_seconds=preparation, samples_seconds=samples,
              median_seconds={key: statistics.median(value) for key, value in samples.items()},
              mean_seconds={key: statistics.mean(value) for key, value in samples.items()})
(experiment / "snapshot_check.json").write_text(json.dumps(result, indent=2))
print(json.dumps({key: value for key, value in result.items() if key != "samples_seconds"}, indent=2), flush=True)

if "--profile" in sys.argv:
    from collections import Counter
    options = jax.profiler.ProfileOptions()
    options.host_tracer_level = 3
    options.python_tracer_level = 0
    options.raise_error_on_start_failure = True
    with jax.profiler.trace(str(experiment / "profiles" / "primer"), profiler_options=options):
        jax.block_until_ready(jnp.arange(4096, dtype=jnp.float64) + 1.)
    counts = []
    for mode, function in functions.items():
        folder = experiment / "profiles" / mode
        if folder.exists():
            raise FileExistsError(folder)
        with jax.profiler.trace(str(folder), profiler_options=options):
            for repeat in range(5):
                jax.block_until_ready(function(runtime))
        trace = next(folder.glob("plugins/profile/*/*.trace.json.gz"))
        events = json.load(gzip.open(trace))["traceEvents"]
        gpu_pids = {e["pid"] for e in events if e.get("name") == "process_name"
                    and "/device:GPU:" in e["args"]["name"]}
        gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_pids]
        assert gpu
        copies = Counter(e["name"] for e in gpu if "memcpy_details" in e.get("args", {}))
        counts.append(dict(mode=mode, calls=5,
                           kernels_per_call=sum("memcpy_details" not in e.get("args", {}) for e in gpu)/5,
                           copies_per_call={key: count/5 for key, count in copies.items()},
                           sync_per_call=sum(e.get("ph") == "X" and e.get("name") == "cuStreamSynchronize"
                                             for e in events)/5))
    (experiment / "feedback.json").write_text(json.dumps(counts, indent=2))
