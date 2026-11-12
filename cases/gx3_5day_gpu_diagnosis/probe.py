"""Check CUDA/NVTX capture before launching the model."""
import ctypes
import jax
import jax.numpy as jnp

cuda = ctypes.CDLL("libcuda.so.1")
nvtx = ctypes.CDLL("libnvToolsExt.so.1")
nvtx.nvtxRangePushA.argtypes = [ctypes.c_char_p]
advance = jax.jit(lambda values: values * values + 1.)
values = jnp.ones((1024, 1024))
jax.block_until_ready(advance(values))
assert cuda.cuProfilerStart() == 0
nvtx.nvtxRangePushA(b"capture_probe")
for repeat in range(5):
    values = jax.block_until_ready(advance(values))
nvtx.nvtxRangePop()
assert cuda.cuProfilerStop() == 0
print("Capture probe completed", flush=True)
