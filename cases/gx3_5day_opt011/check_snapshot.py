"""Validate and time therm1 batch-loop unrolling on real late-step inputs."""
import gzip
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

root = Path.cwd()
experiment = Path("cases/gx3_5day_opt011")
snapshots = Path("cases/gx3_5day_opt010/baseline_capture")
sys.path.insert(0, str(root))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(root / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod as step
from icepack.columnphysics import icepack_therm_vertical as vertical
from reference import load_baseline
jax.config.update("jax_enable_x64", True)
functions, preparation = {}, {}
variants = dict(baseline=load_baseline(), candidate=vertical._icepack_step_therm1_batch)
result = dict(preparation=preparation, steps=[], boundary_checks=[])
for number in (30, 50):
    with gzip.open(snapshots / f"therm1_step{number}.pkl.gz", "rb") as stream:
        values = list(pickle.load(stream))
    dynamic_indices = (0,1,2,3,4,5,13,14,15)
    runtime = {i:jax.tree.map(jnp.asarray,values[i]) for i in dynamic_indices}
    if number == 30:
        for mode, implementation in variants.items():
            vertical._icepack_step_therm1_batch = implementation
            jax.clear_caches()
            start = time.perf_counter()
            lowered = jax.jit(lambda dynamic: step._therm1_compiled(
                *[dynamic[i] if i in dynamic else value for i,value in enumerate(values)])).lower(runtime)
            lowering = time.perf_counter()-start
            start = time.perf_counter()
            functions[mode] = lowered.compile()
            compilation = time.perf_counter()-start
            start = time.perf_counter()
            jax.block_until_ready(functions[mode](runtime))
            preparation[mode]=dict(lowering=lowering,compile_or_load=compilation,first_execution=time.perf_counter()-start)
            print("Prepared", mode, preparation[mode], flush=True)
    answers = [jax.device_get(function(runtime)) for function in functions.values()]
    for x,y in zip(jax.tree.leaves(answers[0]),jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(x,y)
        assert np.all(np.isfinite(y))
    samples={mode:[] for mode in functions}
    for repeat in range(44):
        for mode in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            start=time.perf_counter()
            jax.block_until_ready(functions[mode](runtime))
            elapsed=time.perf_counter()-start
            if repeat>=4:
                samples[mode].append(elapsed)
    row=dict(step=number,equal_fields=len(jax.tree.leaves(answers[0])),samples_seconds=samples,
             mean_ms={k:statistics.mean(v)*1000 for k,v in samples.items()},
             median_ms={k:statistics.median(v)*1000 for k,v in samples.items()})
    result["steps"].append(row)
    (experiment/"snapshot_check.json").write_text(json.dumps(result,indent=2))
    print("Result",number,row["mean_ms"],row["median_ms"],flush=True)

shape=runtime[0]["aice"].shape
ilo,ihi,jlo,jhi=values[6]
score=np.asarray(runtime[0]["aice"])[ilo:ihi+1,jlo:jhi+1]
i,j=np.unravel_index(np.argmax(score),score.shape)
i,j=i+ilo,j+jlo
empty,dense=dict(runtime),dict(runtime)
empty[0]=dict(runtime[0])
for name in ("aice","aicen","aicen_init","vice","vicen","vicen_init","vsno","vsnon","vsnon_init"):
    empty[0][name]=jnp.zeros_like(runtime[0][name])
for group in (0,1,2,3,4):
    dense[group]={name:jnp.broadcast_to(value[i,j],value.shape)
                  if value.ndim>=2 and value.shape[:2]==shape else value for name,value in runtime[group].items()}
for name,data in (("no_ice",empty),("dense_ice",dense),("no_ice_again",empty),("original",runtime)):
    answers=[]
    for mode,function in functions.items():
        print("Boundary", name, mode, flush=True)
        answers.append(jax.device_get(function(data)))
    for x,y in zip(jax.tree.leaves(answers[0]),jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(x,y)
        assert np.all(np.isfinite(y))
    result["boundary_checks"].append(dict(scenario=name,equal_fields=len(jax.tree.leaves(answers[0]))))
    print("PASS",name,flush=True)
(experiment/"snapshot_check.json").write_text(json.dumps(result,indent=2))
