"""Count radiation kernels and transfers on the same warmed step-50 input."""
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

root=Path.cwd()
experiment=Path("cases/gx3_5day_opt012")
sys.path.insert(0,str(root))
os.environ["JAX_PLATFORMS"]="cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["JAX_COMPILATION_CACHE_DIR"]=str(root/"cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"]="1"
import jax
import jax.numpy as jnp
from cicecore.cicedyn.general import ice_step_mod
from reference import load_baseline
jax.config.update("jax_enable_x64",True)
with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture/radiation_step50.pkl.gz"),"rb") as stream:
    values=list(pickle.load(stream))
values[0]=jax.tree.map(jnp.asarray,values[0])
summary={}
for mode,function in (("baseline",load_baseline()),("candidate",ice_step_mod._step_radiation_compiled)):
    profile=experiment/("profile_"+mode)
    profile.mkdir(exist_ok=False)
    for _ in range(4):
        jax.block_until_ready(function(*values))
    with jax.profiler.trace(str(profile)):
        for repeat in range(5):
            with jax.profiler.TraceAnnotation("radiation_check",iteration=repeat):
                jax.block_until_ready(function(*values))
    trace=next(profile.glob("plugins/profile/*/*.trace.json.gz"))
    with gzip.open(trace,"rt") as stream:
        events=json.load(stream)["traceEvents"]
    gpu_ids={e["pid"] for e in events if e.get("name")=="process_name"
             and "/device:GPU:" in e.get("args",{}).get("name","")}
    host=[e for e in events if e.get("ph")=="X" and e["pid"] not in gpu_ids]
    windows=[e for e in host if e["name"]=="radiation_check"]
    assert len(windows)==5
    selected=[e for e in host if any(w["ts"]<=e["ts"]<w["ts"]+w["dur"] for w in windows)]
    correlations={e["args"]["correlation_id"] for e in selected
                  if "device_id" in e.get("args",{}) and "correlation_id" in e["args"]}
    gpu=[e for e in events if e.get("ph")=="X" and e["pid"] in gpu_ids
         and e.get("args",{}).get("correlation_id") in correlations]
    kernels=[e for e in gpu if "memcpy_details" not in e.get("args",{})]
    assert kernels,"Missing correlated GPU kernels"
    summary[mode]=dict(calls=5,kernels_per_call=len(kernels)/5,
        device_transfers_per_call=(len(gpu)-len(kernels))/5,
        stream_sync_per_call=sum(e["name"]=="cuStreamSynchronize" for e in selected)/5,
        note="Isolated warmed synchronized calls. Counts are not full-step utilization or GPU occupancy.")
    print(mode,summary[mode],flush=True)
(experiment/"radiation_profile.json").write_text(json.dumps(summary,indent=2))
