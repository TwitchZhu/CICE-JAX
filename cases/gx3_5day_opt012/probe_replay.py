"""Isolate therm1 replay failures in one process per implementation."""
import argparse
import faulthandler
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
parser.add_argument("--variant", choices=("baseline", "unroll"), default="baseline")
parser.add_argument("--no-graphs", action="store_true")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()
experiment = Path("cases/gx3_5day_opt012")
output = experiment / args.label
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
jax.config.update("jax_enable_x64", True)
source = Path("cases/gx3_5day_opt011/baseline_batch.txt").read_text()
if args.variant == "unroll":
    old = '''    updated = lax.map(
        lambda item: lax.cond(item[0] * capacity < count, advance, background, item[1]),
        (jnp.arange(groups), selected))'''
    new = '''    _, updated = lax.scan(
        lambda carry, item: (carry, lax.cond(
            item[0] * capacity < count, advance, background, item[1])),
        None, (jnp.arange(groups), selected), unroll=2)'''
    assert old in source
    source = source.replace(old,new)
namespace = dict(vertical.__dict__)
exec(compile(source,"probe_batch.py","exec"),namespace)
vertical._icepack_step_therm1_batch = namespace["_icepack_step_therm1_batch"]
(output/"batch_source.txt").write_text(source)
result = dict(options=vars(args),jax=jax.__version__,source_sha256=hashlib.sha256(source.encode()).hexdigest(),cases=[])
dynamic_indices = (0,1,2,3,4,5,13,14,15)
for index,scenario in enumerate(("step30", "step50", "no_ice", "dense_ice", "no_ice_again", "step30_again")):
    number = 30 if scenario.startswith("step30") else 50
    print("LOAD",scenario,flush=True)
    with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture")/f"therm1_step{number}.pkl.gz","rb") as stream:
        values = list(pickle.load(stream))
    if scenario.startswith("no_ice"):
        values[0] = dict(values[0])
        for name in ("aice","aicen","aicen_init","vice","vicen","vicen_init","vsno","vsnon","vsnon_init"):
            values[0][name] = np.zeros_like(values[0][name])
    if scenario == "dense_ice":
        shape = values[0]["aice"].shape
        ilo,ihi,jlo,jhi = values[6]
        score = values[0]["aice"][ilo:ihi+1,jlo:jhi+1]
        i,j = np.unravel_index(np.argmax(score),score.shape)
        i,j = i+ilo,j+jlo
        for group in (0,1,2,3,4):
            values[group] = {name:np.broadcast_to(value[i,j],value.shape).copy()
                if value.ndim>=2 and value.shape[:2]==shape else value for name,value in values[group].items()}
    runtime = {i:jax.tree.map(jnp.asarray,values[i]) for i in dynamic_indices}
    jax.block_until_ready(runtime)
    if index == 0:
        static_values = values
        compiler_options = {"xla_gpu_enable_command_buffer":""} if args.no_graphs else None
        start = time.perf_counter()
        lowered = jax.jit(lambda dynamic:step._therm1_compiled(
            *[dynamic[i] if i in dynamic else value for i,value in enumerate(static_values)]),
            compiler_options=compiler_options).lower(runtime)
        result["lower_seconds"] = time.perf_counter()-start
        print("COMPILE",args.variant,"graphs",not args.no_graphs,flush=True)
        start = time.perf_counter()
        function = lowered.compile()
        result["compile_or_load_seconds"] = time.perf_counter()-start
        print("COMPILED",result["compile_or_load_seconds"],flush=True)
    times = []
    for repeat in range(args.repeats):
        print("EXECUTE",scenario,repeat,flush=True)
        start = time.perf_counter()
        answer = jax.device_get(function(runtime))
        times.append(time.perf_counter()-start)
        leaves = jax.tree.leaves(answer)
        assert all(np.all(np.isfinite(value)) for value in leaves)
        print("RETURNED",scenario,repeat,flush=True)
    np.savez_compressed(output/(scenario+".npz"),*leaves)
    result["cases"].append(dict(scenario=scenario,arrays=len(leaves),seconds=times,finite=True))
    (output/"result.json").write_text(json.dumps(result,indent=2))
    del answer,leaves,runtime
print("PASS",args.label,flush=True)
