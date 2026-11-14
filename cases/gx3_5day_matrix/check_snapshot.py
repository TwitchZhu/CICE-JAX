"""Compile both matrix implementations, then compare and time identical therm1 input."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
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
from icepack.columnphysics import icepack_therm_mushy as mushy
from reference import load_baseline, NAMES, SOURCE, ROOT, BASELINE

jax.config.update("jax_enable_x64", True)
with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
    with archive.open("therm1_input.pkl") as stream:
        values = list(pickle.load(stream))
for index in (0, 1, 2, 3, 4, 5, 13):
    values[index] = jax.tree.map(jnp.asarray, values[index])
values[11] = tuple(sorted(dict(values[11], therm1_active_capacity=4096).items()))
dynamic_indices = (0, 1, 2, 3, 4, 5, 13, 14, 15)
runtime = {i: values[i] for i in dynamic_indices}
implementations = dict(baseline=load_baseline(), candidate={name: getattr(mushy, name) for name in NAMES})
functions, preparation, outputs = {}, {}, {}
for mode, replacements in implementations.items():
    for name, function in replacements.items():
        setattr(mushy, name, function)
    jax.clear_caches()
    start = time.perf_counter()
    lowered = jax.jit(lambda dynamic: step._therm1_compiled(
        *[dynamic[i] if i in dynamic else value for i, value in enumerate(values)])).lower(runtime)
    lowering = time.perf_counter() - start
    start = time.perf_counter()
    functions[mode] = lowered.compile()
    compilation = time.perf_counter() - start
    start = time.perf_counter()
    outputs[mode] = jax.block_until_ready(functions[mode](runtime))
    first_execution = time.perf_counter() - start
    preparation[mode] = dict(lowering=lowering, compile_or_load=compilation, first_execution=first_execution)
    (experiment / (mode + ".hlo.txt")).write_text(functions[mode].as_text())
    print(mode, preparation[mode], flush=True)

fields, differences = 0, []
for group, (left, right) in enumerate(zip(jax.device_get(outputs["baseline"]), jax.device_get(outputs["candidate"]))):
    assert left.keys() == right.keys()
    for name in left:
        fields += 1
        x, y = left[name], right[name]
        if not np.array_equal(x, y):
            differences.append(dict(group=group, field=name,
                                    max_abs=float(np.max(np.abs(x.astype(float)-y.astype(float))))))
        assert np.all(np.isfinite(y)), name
samples = {mode: [] for mode in functions}
for repeat in range(44):
    for mode in (("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")):
        start = time.perf_counter()
        jax.block_until_ready(functions[mode](runtime))
        elapsed = time.perf_counter() - start
        if repeat >= 4:
            samples[mode].append(elapsed)
result = dict(baseline_commit=BASELINE, candidate_sha256=hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
              fields=fields, differences=differences, preparation_seconds=preparation, samples_seconds=samples,
              median_seconds={key: statistics.median(value) for key, value in samples.items()},
              mean_seconds={key: statistics.mean(value) for key, value in samples.items()})
(experiment / ("snapshot_repeat.json" if "--diagnostics" in sys.argv else "snapshot_check.json")).write_text(
    json.dumps(result, indent=2))
print("Fields", fields, "differences", differences, "median", result["median_seconds"], flush=True)
assert not differences, differences

if "--diagnostics" in sys.argv:
    from collections import Counter
    import gzip

    shape = runtime[0]["aice"].shape
    ilo, ihi, jlo, jhi = values[6]
    physical = np.asarray(runtime[0]["aice"])[ilo:ihi+1, jlo:jhi+1]
    i, j = np.unravel_index(np.argmax(physical), physical.shape)
    i, j = i + ilo, j + jlo
    scenarios = {"step20": dict(runtime), "no_ice": dict(runtime), "dense_ice": dict(runtime)}
    scenarios["no_ice"][0] = dict(runtime[0])
    for name in ("aice", "aicen", "aicen_init", "vice", "vicen", "vicen_init", "vsno", "vsnon", "vsnon_init"):
        scenarios["no_ice"][0][name] = jnp.zeros_like(runtime[0][name])
    for group in (0, 1, 2, 3, 4):
        scenarios["dense_ice"][group] = {
            name: jnp.broadcast_to(value[i, j], value.shape)
            if value.ndim >= 2 and value.shape[:2] == shape else value
            for name, value in runtime[group].items()}
    checks = []
    for scenario in ("step20", "no_ice", "dense_ice", "no_ice", "step20"):
        answers = [jax.device_get(function(scenarios[scenario])) for function in functions.values()]
        for x, y in zip(jax.tree.leaves(answers[0]), jax.tree.leaves(answers[1])):
            np.testing.assert_array_equal(x, y)
            assert np.all(np.isfinite(y))
        checks.append(dict(scenario=scenario, arrays=len(jax.tree.leaves(answers[0])), equal=True, finite=True))
    (experiment / "replay_check.json").write_text(json.dumps(checks, indent=2))
    print("Replay checks passed", flush=True)

    options = jax.profiler.ProfileOptions()
    options.host_tracer_level = 3
    options.python_tracer_level = 0
    options.raise_error_on_start_failure = True
    profile = experiment / "profiles"
    if profile.exists():
        raise FileExistsError(profile)
    with jax.profiler.trace(str(profile / "primer"), profiler_options=options):
        jax.block_until_ready(jnp.arange(4096, dtype=jnp.float64) + 1.)
    counts = []
    for mode, function in functions.items():
        jax.block_until_ready(function(runtime))
        folder = profile / mode
        with jax.profiler.trace(str(folder), profiler_options=options):
            for repeat in range(5):
                with jax.profiler.TraceAnnotation("therm1_matrix", mode=mode, repeat=repeat):
                    jax.block_until_ready(function(runtime))
        trace = next(folder.glob("plugins/profile/*/*.trace.json.gz"))
        events = json.load(gzip.open(trace))["traceEvents"]
        gpu_pids = {e["pid"] for e in events if e.get("name") == "process_name"
                    and "/device:GPU:" in e["args"]["name"]}
        gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_pids]
        assert gpu, "GPU capture missing"
        copies = Counter(e["name"] for e in gpu if "memcpy_details" in e.get("args", {}))
        row = dict(mode=mode, calls=5, trace=str(trace.relative_to(experiment)),
                   kernels_per_call=sum("memcpy_details" not in e.get("args", {}) for e in gpu)/5,
                   device_copies_per_call={key: value/5 for key, value in copies.items()},
                   sync_per_call=sum(e.get("ph") == "X" and e.get("name") == "cuStreamSynchronize"
                                     for e in events)/5)
        counts.append(row)
        print(row, flush=True)
    (experiment / "feedback.json").write_text(json.dumps(counts, indent=2))
