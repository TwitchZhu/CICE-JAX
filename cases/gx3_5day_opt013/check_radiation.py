"""Validate and time shared radiation background computation."""
import faulthandler
import argparse
import gzip
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

faulthandler.enable()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
args=parser.parse_args()
root=Path.cwd()
experiment=Path("cases/gx3_5day_opt013")
result_path=experiment/(args.label+".json")
if result_path.exists():
    raise FileExistsError(result_path)
sys.path.insert(0,str(root))
os.environ["JAX_PLATFORMS"]="cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["JAX_COMPILATION_CACHE_DIR"]=str(root/"cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"]="1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod
from reference_radiation import load_baseline
jax.config.update("jax_enable_x64",True)
functions=dict(baseline=load_baseline(),candidate=ice_step_mod._step_radiation_compiled)
result=dict(steps=[],boundaries=[])
for step in (30,50):
    with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture")/f"radiation_step{step}.pkl.gz","rb") as stream:
        values=list(pickle.load(stream))
    values[0]=jax.tree.map(jnp.asarray,values[0])
    answers=[]
    preparation={}
    for mode,function in functions.items():
        print("PREPARE",step,mode,flush=True)
        start=time.perf_counter()
        answer=jax.device_get(function(*values))
        preparation[mode]=time.perf_counter()-start
        answers.append(answer)
        print("PREPARED",step,mode,preparation[mode],flush=True)
    assert jax.tree.structure(answers[0])==jax.tree.structure(answers[1])
    for x,y in zip(jax.tree.leaves(answers[0]),jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(x,y)
        assert np.all(np.isfinite(y))
    samples={mode:[] for mode in functions}
    for repeat in range(64):
        for mode in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            start=time.perf_counter()
            jax.block_until_ready(functions[mode](*values))
            if repeat>=4:
                samples[mode].append(time.perf_counter()-start)
    row=dict(step=step,equal_fields=len(jax.tree.leaves(answers[0])),preparation_seconds=preparation,
             samples_seconds=samples,median_ms={k:statistics.median(v)*1000 for k,v in samples.items()},
             mean_ms={k:statistics.mean(v)*1000 for k,v in samples.items()})
    result["steps"].append(row)
    print("RESULT",step,row["median_ms"],row["mean_ms"],flush=True)
    result_path.write_text(json.dumps(result,indent=2))

tree=values[0]
ice=tree["state"]["ice_state"]
shape=ice["aicen"].shape[:2]
valid=np.asarray(tree["constants"]["ice_grid"]["tmask"])
score=np.where(valid,np.min(np.asarray(ice["aicen"]),axis=-1),-1.)
i,j=np.unravel_index(np.argmax(score),score.shape)
assert score[i,j]>float(tree["parameters"]["icepack_parameters"]["puny"])
for scenario in ("no_ice","night","dense_ice","no_ice_again","original"):
    state=dict(tree["state"])
    ice=dict(state["ice_state"])
    flux=dict(state["ice_flux"])
    if scenario.startswith("no_ice"):
        ice["aicen"]=jnp.zeros_like(ice["aicen"])
    elif scenario=="night":
        for name in ("swvdr","swvdf","swidr","swidf","swuvrdr","swuvrdf","swpardr","swpardf"):
            flux[name]=jnp.zeros_like(flux[name])
    elif scenario=="dense_ice":
        ice={name:jnp.broadcast_to(value[i,j],value.shape)
             if value.ndim>=2 and value.shape[:2]==shape else value for name,value in ice.items()}
    state["ice_state"],state["ice_flux"]=ice,flux
    data=[dict(tree,state=state),*values[1:]]
    answers=[]
    for mode,function in functions.items():
        print("BOUNDARY",scenario,mode,flush=True)
        answers.append(jax.device_get(function(*data)))
    for x,y in zip(jax.tree.leaves(answers[0]),jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(x,y,err_msg=scenario)
        assert np.all(np.isfinite(y)),scenario
    samples={mode:[] for mode in functions}
    for repeat in range(24):
        for mode in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            start=time.perf_counter()
            jax.block_until_ready(functions[mode](*data))
            if repeat>=4:
                samples[mode].append(time.perf_counter()-start)
    result["boundaries"].append(dict(scenario=scenario,equal_fields=len(jax.tree.leaves(answers[0])),
        samples_seconds=samples,median_ms={k:statistics.median(v)*1000 for k,v in samples.items()}))
    print("PASS",scenario,flush=True)
result_path.write_text(json.dumps(result,indent=2))
