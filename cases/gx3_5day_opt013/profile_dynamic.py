"""Profile warmed reset and stress calls on the same saved model state."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import pickle
import re
import sys

experiment = Path("cases/gx3_5day_opt013")
sys.path.insert(0, str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
from cicecore.cicedyn.general import ice_flux, ice_step_mod

jax.config.update("jax_enable_x64", True)
with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture/radiation_step50.pkl.gz"), "rb") as stream:
    values = list(pickle.load(stream))
tree = jax.tree.map(jnp.asarray, values[0])
static = {name: dict(items) for name, items in values[1]}
static["ice_dyn_shared"] = {"grid_ice": "B"}
namelist = Path("cases/gx3_5day_opt012/rad_candidate3/ice_in").read_text()
domain = {name: re.search(r"^\s*" + name + r"\s*=\s*'([^']+)'", namelist, re.M)[1]
          for name in ("ew_boundary_type", "ns_boundary_type")}
config = (("ice_domain_size", dict(values[1])["ice_domain_size"]),
          ("ice_domain", tuple(sorted(domain.items()))))

def reset_candidate():
    state = dict(tree["state"])
    flags = static["icepack_tracers"]
    updates = ice_step_mod._dynamic_history_compiled(
        state["ice_state"], state["ice_flux"], "B", bool(flags["tr_iage"]), int(flags["nt_iage"]))
    for name, changes in updates.items():
        state[name] = {**state[name], **changes}
    return {**tree, "state": state}

def stress_candidate():
    reduced = {
        "state": {
            "ice_state": {"aiU": tree["state"]["ice_state"]["aiU"]},
            "ice_flux": {name: tree["state"]["ice_flux"][name] for name in (
                "strocnxU", "strocnyU", "strocnxT_iavg", "strocnyT_iavg")},
        },
        "constants": {
            "ice_grid": {name: tree["constants"]["ice_grid"][name]
                         for name in ("uarea", "uvm", "tarea")},
            "ice_boundary": {"iglob": tree["constants"]["ice_boundary"]["iglob"]},
        },
    }
    return ice_step_mod._horizontal_stress_compiled(reduced, config)

functions = {
    "reset_baseline": lambda: ice_flux.init_history_dyn(tree, static),
    "reset_candidate": reset_candidate,
    "stress_baseline": lambda: ice_step_mod._horizontal_stress_compiled(tree, config),
    "stress_candidate": stress_candidate,
}
summary = {}
for mode, function in functions.items():
    profile = experiment / ("profile_" + mode)
    profile.mkdir(exist_ok=False)
    for _ in range(4):
        jax.block_until_ready(function())
    with jax.profiler.trace(str(profile)):
        for repeat in range(10):
            with jax.profiler.TraceAnnotation("dynamic_check", iteration=repeat):
                jax.block_until_ready(function())
    trace = next(profile.rglob("*.trace.json.gz"))
    with gzip.open(trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_ids = {e["pid"] for e in events if e.get("name") == "process_name"
               and "/device:GPU:" in e.get("args", {}).get("name", "")}
    host = [e for e in events if e.get("ph") == "X" and e["pid"] not in gpu_ids]
    windows = [e for e in host if e["name"] == "dynamic_check"]
    assert len(windows) == 10
    selected = [e for e in host if any(w["ts"] <= e["ts"] < w["ts"] + w["dur"] for w in windows)]
    correlations = {e["args"]["correlation_id"] for e in selected
                    if "device_id" in e.get("args", {}) and "correlation_id" in e["args"]}
    gpu = [e for e in events if e.get("ph") == "X" and e["pid"] in gpu_ids
           and e.get("args", {}).get("correlation_id") in correlations]
    kernels = [e for e in gpu if "memcpy_details" not in e.get("args", {})]
    # A compiled reset may return constants/aliases without launching a kernel.
    if mode.endswith("baseline"):
        assert kernels, "Missing GPU events for the baseline"
    transfers = Counter(e["name"] for e in gpu if "memcpy_details" in e.get("args", {}))
    summary[mode] = dict(calls=10, gpu_track_present=bool(gpu_ids), kernels_per_call=len(kernels)/10,
        transfers_per_call={k: v/10 for k, v in transfers.items()},
        stream_sync_per_call=sum(e["name"] == "cuStreamSynchronize" for e in selected)/10)
    print(mode, summary[mode], flush=True)
(experiment / "dynamic_profile.json").write_text(json.dumps(summary, indent=2))
