"""Count GPU work for the isolated final-halo operation after warmup."""
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

sys.path.insert(0,str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
from cicecore.drivers.standalone.cice import CICE_RunMod as run
from reference import baseline_halo
jax.config.update("jax_enable_x64",True)
experiment = Path("cases/gx3_5day_opt011")
with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture/radiation_step50.pkl.gz"),"rb") as stream:
    values = pickle.load(stream)
tree = values[0]
array = jnp.asarray(tree["state"]["ice_flux"]["scale_factor"])
iglob = jnp.asarray(tree["constants"]["ice_boundary"]["iglob"])
static = {name:dict(items) for name,items in values[1]}
config = (("ice_domain_size",tuple(sorted(static["ice_domain_size"].items()))),
          ("ice_domain",(("ew_boundary_type","cyclic"),("ns_boundary_type","open"))))
summary = {}
for mode,function in (("baseline",baseline_halo),("candidate",run._scale_factor_halo_compiled)):
    profile = experiment / ("profile_"+mode)
    profile.mkdir(exist_ok=False)
    for _ in range(4):
        jax.block_until_ready(function(array,config,iglob))
    with jax.profiler.trace(str(profile)):
        for repeat in range(5):
            with jax.profiler.TraceAnnotation("halo_check",iteration=repeat):
                jax.block_until_ready(function(array,config,iglob))
    trace = next(profile.glob("plugins/profile/*/*.trace.json.gz"))
    with gzip.open(trace,"rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_ids = {e["pid"] for e in events if e.get("name")=="process_name"
               and "/device:GPU:" in e.get("args",{}).get("name","")}
    host = [e for e in events if e.get("ph")=="X" and e["pid"] not in gpu_ids]
    windows = [e for e in host if e["name"]=="halo_check"]
    assert len(windows)==5
    apis = {e["args"]["correlation_id"] for e in host
            if "device_id" in e.get("args",{}) and "correlation_id" in e["args"]
            and any(w["ts"]<=e["ts"]<w["ts"]+w["dur"] for w in windows)}
    gpu = [e for e in events if e.get("ph")=="X" and e["pid"] in gpu_ids
           and e.get("args",{}).get("correlation_id") in apis]
    kernels = [e for e in gpu if "memcpy_details" not in e.get("args",{})]
    assert kernels, "Missing correlated GPU kernel events"
    summary[mode] = dict(calls=5,kernels_per_call=len(kernels)/5,
        modules=sorted({e.get("args",{}).get("hlo_module","unknown") for e in kernels}),
        note="Kernel counts only; isolated synchronized calls are not full-step timing or GPU utilization.")
    print(mode,summary[mode],flush=True)
(experiment/"halo_profile.json").write_text(json.dumps(summary,indent=2))
