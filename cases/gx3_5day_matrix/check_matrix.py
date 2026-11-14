"""Compare all four boundary formulations, layer counts, dtypes and tangent responses."""
import inspect
import json
import os
from pathlib import Path
import sys

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parents[1]))
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from icepack.columnphysics import icepack_therm_mushy as mushy
from reference import load_baseline, NAMES

jax.config.update("jax_enable_x64", True)
baseline = load_baseline()
checks = []
for dtype in (jnp.float32, jnp.float64):
    for ni, ns in ((1, 1), (7, 1), (4, 3)):
        parameters = {name: jnp.asarray(value, dtype=dtype) for name, value in
                      dict(cp_ocn=4218., rhow=1026., rhoi=917., cp_ice=2106., Lfresh=334000., rhos=330.).items()}
        data = {name: jnp.asarray(value, dtype=dtype) for name, value in
                dict(Tsf=-12., Tbot=-1.8, qpond=0., qocn=-7.8e6, w=1e-8, hilyr=.3,
                     hslyr=.1, dt=3600., fsurfn=-50., dfsurfn_dTsf=-8.).items()}
        data.update(parameters=parameters, zqin0=jnp.linspace(-3e8, -2e8, ni, dtype=dtype),
                    zqsn0=jnp.linspace(-1.2e8, -1.1e8, ns, dtype=dtype),
                    phi=jnp.linspace(.02, .15, ni, dtype=dtype),
                    q=jnp.linspace(0., 1e-7, ni+1, dtype=dtype),
                    Iswabs=jnp.linspace(2., .1, ni, dtype=dtype),
                    Sswabs=jnp.full((ns,), 1., dtype=dtype))
        for name in NAMES:
            length = ni + (0 if "nosnow" in name else ns) + 1
            data.update(dxp=jnp.linspace(.1, .3, length, dtype=dtype),
                        kcstar=jnp.linspace(.5, 2., length, dtype=dtype))
            keys = tuple(inspect.signature(baseline[name]).parameters)
            operands = {key: data[key] for key in keys}
            left = jax.jit(baseline[name])(**operands)
            right = jax.jit(getattr(mushy, name))(**operands)
            differences = []
            for diagonal, (a, b) in enumerate(zip(left, right)):
                differences.append(dict(diagonal=diagonal, exactly_equal=bool(np.array_equal(a, b)),
                                        max_abs=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))))
                np.testing.assert_allclose(a, b, rtol=8*np.finfo(np.dtype(dtype)).eps, atol=0.)
                assert a.dtype == b.dtype == dtype
            gradients = []
            for function in (baseline[name], getattr(mushy, name)):
                tangent = jnp.linspace(.01, .02, ni, dtype=dtype)
                _, derivative = jax.jit(lambda x, t: jax.jvp(
                    lambda phi: function(**dict(operands, phi=phi)), (x,), (t,)))(operands["phi"], tangent)
                gradients.append(derivative)
            for a, b in zip(*gradients):
                np.testing.assert_allclose(a, b, rtol=1e-6 if dtype == jnp.float32 else 1e-13, atol=0.)
            checks.append(dict(function=name, ice_layers=ni, snow_layers=ns, dtype=str(dtype),
                               platform=jax.default_backend(), diagonal_differences=differences,
                               matrices_within_8eps=True, tangent_within_tolerance=True))
(experiment / "matrix_check.json").write_text(json.dumps(checks, indent=2))
print("PASS", len(checks), "matrix and tangent comparisons", flush=True)
