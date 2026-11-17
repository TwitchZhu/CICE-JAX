"""Count warmed remap GPU work and compiler-estimated temporary storage."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

experiment = Path("cases/gx3_5day_opt014")
sys.path.insert(0, str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
from cicecore.cicedyn.dynamics import ice_transport_driver, ice_transport_remap
from reference import load_baseline

jax.config.update("jax_enable_x64", True)
with gzip.open(experiment / "baseline_capture/remap_step50.pkl.gz", "rb") as stream:
    values = list(pickle.load(stream))
runtime = jax.tree.map(jnp.asarray, tuple(values[:5]))
candidate = ice_transport_remap.transport_integrals
summary = {}
for mode, integral in (("baseline", load_baseline()), ("candidate", candidate)):
    profile = experiment / ("profile_" + mode)
    profile.mkdir(exist_ok=False)
    ice_transport_remap.transport_integrals = integral
    ice_transport_driver._transport_remap.clear_cache()
    compiled = jax.jit(lambda dynamic: ice_transport_driver._transport_remap(
        *dynamic, *values[5:])).lower(runtime).compile()
    memory = compiled.memory_analysis()
    for _ in range(4):
        jax.block_until_ready(compiled(runtime))
    with jax.profiler.trace(str(profile)):
        for repeat in range(10):
            with jax.profiler.TraceAnnotation("remap_check", iteration=repeat):
                jax.block_until_ready(compiled(runtime))
    trace = next(profile.rglob("*.trace.json.gz"))
    with gzip.open(trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_ids = {e["pid"] for e in events if e.get("name") == "process_name"
               and "/device:GPU:" in e.get("args", {}).get("name", "")}
    host = [e for e in events if e.get("ph") == "X" and e["pid"] not in gpu_ids]
    windows = [e for e in host if e["name"] == "remap_check"]
    assert len(windows) == 10
    selected = [e for e in host if any(w["ts"] <= e["ts"] < w["ts"] + w["dur"] for w in windows)]
    correlations = {e["args"]["correlation_id"] for e in selected
                    if "device_id" in e.get("args", {}) and "correlation_id" in e["args"]}
    gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_ids
           and e.get("args", {}).get("correlation_id") in correlations]
    kernels = [e for e in gpu if "memcpy_details" not in e.get("args", {})]
    assert kernels, "Missing correlated remap GPU events"
    intervals = []
    for event in sorted(kernels, key=lambda e: e["ts"]):
        start, end = event["ts"], event["ts"] + event["dur"]
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
    transfers = Counter(e["name"] for e in gpu if "memcpy_details" in e.get("args", {}))
    summary[mode] = dict(calls=10, kernels_per_call=len(kernels)/10,
        kernel_union_ms_per_call=sum(end-start for start, end in intervals)/10000,
        transfers_per_call={k: v/10 for k, v in transfers.items()},
        compiler_memory_bytes={name: getattr(memory, name, None) for name in (
            "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes", "temp_size_in_bytes")},
        note="Compiler storage estimate is not measured memory traffic or SM occupancy.")
    print(mode, summary[mode], flush=True)
(experiment / "remap_profile.json").write_text(json.dumps(summary, indent=2))
