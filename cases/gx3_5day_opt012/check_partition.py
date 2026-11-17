"""Compare stable boolean sorting with prefix-count packing on the GPU."""
import itertools
import json
import os
from pathlib import Path
import statistics
import time

os.environ["JAX_PLATFORMS"]="cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64",True)

@jax.jit
def baseline(active):
    return jnp.argsort(~active,stable=True)

@jax.jit
def candidate(active):
    counts = jnp.cumsum(active,dtype=jnp.int32)
    indices = jnp.arange(active.size,dtype=jnp.int32)
    positions = jnp.where(active,counts-1,counts[-1]+indices-counts)
    return jnp.zeros_like(indices).at[positions].set(indices)

checks=0
for size in range(1,9):
    masks=jnp.asarray(list(itertools.product((False,True),repeat=size)))
    left=jax.jit(jax.vmap(baseline))(masks)
    right=jax.jit(jax.vmap(candidate))(masks)
    np.testing.assert_array_equal(left,right)
    checks+=len(masks)
results=dict(exhaustive_masks=checks,measurements=[])
rng=np.random.default_rng(123)
for size in (11600,58000):
    for fraction in (0.,.15,1.):
        active=jnp.asarray(rng.random(size)<fraction)
        np.testing.assert_array_equal(baseline(active),candidate(active))
        samples={"baseline":[],"candidate":[]}
        functions=dict(baseline=baseline,candidate=candidate)
        for repeat in range(104):
            for name in (("baseline","candidate") if repeat%2==0 else ("candidate","baseline")):
                start=time.perf_counter()
                jax.block_until_ready(functions[name](active))
                if repeat>=4:
                    samples[name].append(time.perf_counter()-start)
        row=dict(size=size,fraction=fraction,samples_seconds=samples,
                 median_ms={k:statistics.median(v)*1000 for k,v in samples.items()})
        results["measurements"].append(row)
        print(size,fraction,row["median_ms"],flush=True)
Path("cases/gx3_5day_opt012/partition_check.json").write_text(json.dumps(results,indent=2))
