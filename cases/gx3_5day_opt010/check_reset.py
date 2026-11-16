"""Check dynamic-history reset on captured step 30/50 state."""
import gzip
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

sys.path.insert(0,str(Path.cwd()))
os.environ["JAX_PLATFORMS"]="cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_flux
from reference import load_reset_baseline
jax.config.update("jax_enable_x64",True)
experiment=Path("cases/gx3_5day_opt010")
functions=dict(baseline=load_reset_baseline(),candidate=ice_flux.init_history_dyn)
result=[]
for step in (30,50):
    with gzip.open(experiment/"baseline_capture"/f"radiation_step{step}.pkl.gz","rb") as stream:
        values=pickle.load(stream)
    tree=jax.tree.map(jnp.asarray,values[0])
    static={name:dict(items) for name,items in values[1]}
    static["ice_dyn_shared"]={"grid_ice":"B"}
    outputs={mode:jax.device_get(function(tree,static)) for mode,function in functions.items()}
    for x,y in zip(jax.tree.leaves(outputs["baseline"]),jax.tree.leaves(outputs["candidate"])):
        np.testing.assert_array_equal(x,y)
    samples={mode:[] for mode in functions}
    for repeat in range(104):
        for mode in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            start=time.perf_counter()
            jax.block_until_ready(functions[mode](tree,static))
            elapsed=time.perf_counter()-start
            if repeat>=4:
                samples[mode].append(elapsed)
    row=dict(step=step,equal_leaves=len(jax.tree.leaves(outputs["baseline"])),samples_seconds=samples,
             median_ms={k:statistics.median(v)*1000 for k,v in samples.items()},
             mean_ms={k:statistics.mean(v)*1000 for k,v in samples.items()})
    print(row["step"],row["median_ms"],row["mean_ms"],flush=True)
    result.append(row)
(experiment/"reset_check.json").write_text(json.dumps(result,indent=2))
