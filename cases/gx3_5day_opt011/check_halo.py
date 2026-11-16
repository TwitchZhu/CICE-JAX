"""Compare eager and fused final halo updates on real and boundary-case arrays."""
import gzip
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

sys.path.insert(0, str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.drivers.standalone.cice import CICE_RunMod as run
from reference import baseline_halo
jax.config.update("jax_enable_x64", True)
experiment = Path("cases/gx3_5day_opt011")
results = {"real_steps": [], "boundaries": []}
functions = {"baseline":baseline_halo, "candidate":run._scale_factor_halo_compiled}
for step in (30, 50):
    with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture") / f"radiation_step{step}.pkl.gz", "rb") as stream:
        values = pickle.load(stream)
    tree = values[0]
    array = jnp.asarray(tree["state"]["ice_flux"]["scale_factor"])
    iglob = jnp.asarray(tree["constants"]["ice_boundary"]["iglob"])
    # This gx3 case uses cyclic longitude and open latitude boundaries.
    static = {name:dict(items) for name,items in values[1]}
    domain = dict(ew_boundary_type="cyclic", ns_boundary_type="open")
    config = (("ice_domain_size", tuple(sorted(static["ice_domain_size"].items()))),
              ("ice_domain", tuple(sorted(domain.items()))))
    outputs = {name:jax.device_get(function(array,config,iglob)) for name,function in functions.items()}
    np.testing.assert_array_equal(outputs["baseline"],outputs["candidate"])
    samples = {name:[] for name in functions}
    for repeat in range(104):
        for name in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
            start = time.perf_counter()
            jax.block_until_ready(functions[name](array,config,iglob))
            if repeat >= 4:
                samples[name].append(time.perf_counter()-start)
    row = dict(step=step,exact=True,samples_seconds=samples,
               median_ms={k:statistics.median(v)*1000 for k,v in samples.items()},
               mean_ms={k:statistics.mean(v)*1000 for k,v in samples.items()})
    results["real_steps"].append(row)
    print(step,row["median_ms"],flush=True)

for ew in ("cyclic", "open", "closed"):
    for ns in ("cyclic", "open", "closed", "tripole", "tripoleT"):
        for trailing in ((), (3,), (2,3)):
            bounds, ghost, nx = (2,9,2,7), 2, 8
            static = {"ice_domain_size":dict(physical_bounds=bounds,nghost=ghost,nx_global=nx),
                      "ice_domain":dict(ew_boundary_type=ew,ns_boundary_type=ns)}
            config = tuple((name,tuple(sorted(items.items()))) for name,items in static.items())
            shape = (12,10)+trailing
            array = jnp.arange(np.prod(shape),dtype=jnp.float64).reshape(shape)/7.
            iglob = jnp.asarray((np.arange(12)-2)%nx+1,dtype=jnp.int32)
            for repeat in range(2):
                current = array+repeat
                left = baseline_halo(current,config,iglob)
                right = run._scale_factor_halo_compiled(current,config,iglob)
                np.testing.assert_array_equal(jax.device_get(left),jax.device_get(right))
            results["boundaries"].append(dict(ew=ew,ns=ns,trailing=trailing,exact=True))
(experiment/"halo_check.json").write_text(json.dumps(results,indent=2))
print("PASS",len(results["boundaries"]),"boundary/shape cases",flush=True)
