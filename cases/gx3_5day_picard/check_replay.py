"""Compare ordinary and GPU-control therm1 on the same archived step-20 therm1 input."""
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parent.parent))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general.ice_step_mod import _therm1_compiled, _therm1_gpu_control_compiled

jax.config.update("jax_enable_x64", True)
if (experiment / "therm1_input.pkl").exists():
    with (experiment / "therm1_input.pkl").open("rb") as stream:
        values = list(pickle.load(stream))
else:
    with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
        with archive.open("therm1_input.pkl") as stream:
            values = list(pickle.load(stream))
for index in (0, 1, 2, 3, 4, 5, 13):
    values[index] = jax.tree.map(jnp.asarray, values[index])
values[11] = tuple(sorted(dict(values[11], therm1_active_capacity=4096).items()))
functions = dict(baseline=_therm1_compiled, candidate=_therm1_gpu_control_compiled)
# Change runtime branch decisions on the same compiled shapes, including
# switching from empty batches to three ice-bearing batches and back.
shape = values[0]["aice"].shape
ilo, ihi, jlo, jhi = values[6]
physical = np.asarray(values[0]["aice"])[ilo:ihi+1,jlo:jhi+1]
index = np.unravel_index(np.argmax(physical),physical.shape)
i,j = index[0]+ilo,index[1]+jlo
cases = {"step20":list(values), "no_ice":list(values), "dense_ice":list(values)}
empty = dict(values[0])
for name in ("aice","aicen","aicen_init","vice","vicen","vicen_init","vsno","vsnon","vsnon_init"):
    if name in empty:
        empty[name] = jnp.zeros_like(empty[name])
cases["no_ice"][0] = empty
for group in (0,1,2,3,4):
    cases["dense_ice"][group] = {name: jnp.broadcast_to(value[i,j],value.shape)
                               if value.ndim>=2 and value.shape[:2]==shape else value
                               for name,value in values[group].items()}
checks=[]
for scenario in ("step20","no_ice","dense_ice","no_ice","step20"):
    result = [jax.device_get(function(*cases[scenario])) for function in functions.values()]
    count=0
    for left,right in zip(jax.tree.leaves(result[0]),jax.tree.leaves(result[1])):
        np.testing.assert_array_equal(left,right)
        assert np.all(np.isfinite(right)),scenario
        count+=1
    row=dict(scenario=scenario,arrays=count,exactly_equal=True,finite=True)
    checks.append(row)
    print(row,flush=True)
(experiment/"replay_check.json").write_text(json.dumps(checks,indent=2))
