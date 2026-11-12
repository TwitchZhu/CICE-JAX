"""Check JAX GPU events and paired launch/synchronization clock bounds."""
import ctypes
from pathlib import Path
import jax
import jax.numpy as jnp

cuda = ctypes.CDLL("libcuda.so.1")
advance = jax.jit(lambda values: values * values + 1.)
values = jnp.ones((1024, 1024))
jax.block_until_ready(advance(values))
options = jax.profiler.ProfileOptions()
options.host_tracer_level = 3
options.python_tracer_level = 0
options.raise_error_on_start_failure = True
with jax.profiler.trace(str(Path(__file__).resolve().parent / "jax_probe_detailed"),
                       create_perfetto_trace=True, profiler_options=options):
    for repeat in range(5):
        with jax.profiler.TraceAnnotation("calibration", repeat=repeat):
            assert cuda.cuCtxSynchronize() == 0
            values = jax.block_until_ready(advance(values))
            assert cuda.cuCtxSynchronize() == 0
print("JAX capture probe completed", flush=True)
