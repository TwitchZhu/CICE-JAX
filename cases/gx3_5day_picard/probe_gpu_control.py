"""Check this XLA/CUDA build's GPU conditional command-buffer support."""
import json
import os
from pathlib import Path
import resource

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)

values = jnp.arange(4096, dtype=jnp.float64)


@jax.jit
def advance(values, count):
    return jax.lax.fori_loop(0, count, lambda i, x: jax.lax.cond(
        i % 2 == 0, lambda y: y * 1.01 + 1., lambda y: y - .5, x), values)


options = {"xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL"}
lowered = advance.lower(values, jnp.asarray(8))
normal = lowered.compile()
candidate = lowered.compile(compiler_options=options)
checks = []
for count in (0, 1, 8, 17):
    left, right = [jax.device_get(function(values, jnp.asarray(count))) for function in (normal, candidate)]
    np.testing.assert_array_equal(left, right)
    checks.append(count)
Path(__file__).with_suffix(".json").write_text(json.dumps(dict(options=options,matching_counts=checks),indent=2))
print("GPU conditional/while command buffer probe passed",flush=True)
