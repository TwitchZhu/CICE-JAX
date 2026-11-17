"""Reproduce the previous mixed-executable benchmark with exact call markers."""
import argparse
import faulthandler
import gzip
import json
import os
from pathlib import Path
import pickle
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
parser.add_argument("--clear-caches", action="store_true")
args = parser.parse_args()
experiment = Path("cases/gx3_5day_opt012")
output = experiment/args.label
output.mkdir(exist_ok=False)
faulthandler.enable()
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd()/"cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0,str(Path.cwd()))
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod as step
from icepack.columnphysics import icepack_therm_vertical as vertical
jax.config.update("jax_enable_x64",True)
functions = {}
result = dict(options=vars(args),preparation={},steps=[])
for number in (30,50):
    with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture")/f"therm1_step{number}.pkl.gz","rb") as stream:
        values = list(pickle.load(stream))
    runtime = {i:jax.tree.map(jnp.asarray,values[i]) for i in (0,1,2,3,4,5,13,14,15)}
    if number==30:
        for mode,label in (("baseline","baseline_replay"),("candidate","unroll_replay")):
            namespace = dict(vertical.__dict__)
            exec(compile((experiment/label/"batch_source.txt").read_text(),"probe_batch.py","exec"),namespace)
            vertical._icepack_step_therm1_batch = namespace["_icepack_step_therm1_batch"]
            if args.clear_caches:
                print("CLEAR",mode,flush=True)
                jax.clear_caches()
            else:
                # Retrace the caller after replacing its callee, without globally
                # clearing caches that may belong to the other executable.
                print("RETRACE_CALLER",mode,flush=True)
                step._therm1_compiled.clear_cache()
            print("PREPARE",mode,flush=True)
            start=time.perf_counter()
            functions[mode] = jax.jit(lambda dynamic:step._therm1_compiled(
                *[dynamic[i] if i in dynamic else value for i,value in enumerate(values)])).lower(runtime).compile()
            result["preparation"][mode]=time.perf_counter()-start
            print("FIRST_EXECUTE",mode,flush=True)
            jax.block_until_ready(functions[mode](runtime))
            print("PREPARED",mode,flush=True)
    answers=[]
    for mode,function in functions.items():
        print("COMPARE",number,mode,flush=True)
        answers.append(jax.device_get(function(runtime)))
        print("COMPARED",number,mode,flush=True)
    for left,right in zip(jax.tree.leaves(answers[0]),jax.tree.leaves(answers[1])):
        np.testing.assert_array_equal(left,right)
    for repeat in range(44):
        for mode in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            print("EXECUTE",number,repeat,mode,flush=True)
            jax.block_until_ready(functions[mode](runtime))
    result["steps"].append(dict(step=number,exact=True,repeats=44))
    (output/"result.json").write_text(json.dumps(result,indent=2))
    print("PASS",number,flush=True)
