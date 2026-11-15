"""Check independent-layer updates and directional derivatives against Git baseline."""
import json
import os
from pathlib import Path
import pickle
import sys
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parents[1]))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from icepack.columnphysics import icepack_therm_mushy as mushy
from icepack.columnphysics import icepack_mushy_physics as physics
from reference import load_baseline, NAMES

jax.config.update("jax_enable_x64", True)
with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
    with archive.open("therm1_input.pkl") as stream:
        values = pickle.load(stream)
parameters = jax.tree.map(jnp.asarray, values[13])
implementations = dict(baseline=load_baseline(), candidate={name: getattr(mushy, name) for name in NAMES})
checks = []
for nilyr, nslyr in ((1, 1), (7, 1), (7, 3)):
    for dtype in (jnp.float64, jnp.float32):
        for snow in (False, True):
            temperature = jnp.linspace(-25., -.5, nilyr, dtype=dtype)
            salinity = jnp.full((nilyr,), 5., dtype=dtype)
            snow_temperature = jnp.full((nslyr,), -5., dtype=dtype)
            ice_energy = physics.icepack_enthalpy_mush_jax(temperature, salinity, parameters).astype(dtype)
            snow_energy = physics.icepack_enthalpy_snow_jax(snow_temperature, parameters).astype(dtype)
            fraction = physics.icepack_mushy_liquid_fraction_jax(temperature, salinity, parameters).astype(dtype)
            results, tangents = {}, {}
            for mode, functions in implementations.items():
                def evaluate(temp):
                    Sbr, qbr = functions["picard_updates"](temp, jnp.zeros_like(temp), jnp.zeros_like(temp), parameters)
                    qbr_only = functions["picard_updates_enthalpy"](temp, jnp.zeros_like(temp), parameters)
                    final = functions["picard_final"](snow, ice_energy, snow_energy, temp, snow_temperature, fraction, parameters)
                    prep = functions["prep_picard"](
                        snow, snow_energy, ice_energy, salinity, jnp.asarray(.3, dtype=dtype), jnp.asarray(.1, dtype=dtype),
                        jnp.full_like(temp, 2.), jnp.full_like(snow_temperature, .3), temp, snow_temperature, parameters)
                    return (Sbr, qbr, qbr_only, *final, *prep)
                result, tangent = jax.jit(lambda temp: jax.jvp(evaluate, (temp,), (jnp.ones_like(temp),)))(temperature)
                results[mode], tangents[mode] = jax.device_get((result, tangent))
            record = dict(nilyr=nilyr, nslyr=nslyr, dtype=str(temperature.dtype), snow=snow)
            for label, outputs in (("values", results), ("jvp", tangents)):
                exact = True
                maximum = 0.
                for x, y in zip(outputs["baseline"], outputs["candidate"]):
                    assert x.dtype == y.dtype and np.all(np.isfinite(y))
                    np.testing.assert_allclose(x, y, rtol=2e-6 if dtype == jnp.float32 else 1e-12, atol=1e-8)
                    exact &= np.array_equal(x, y)
                    maximum = max(maximum, float(np.max(np.abs(x.astype(float)-y.astype(float)))))
                record[label] = dict(exact=bool(exact), max_abs=maximum, finite=True)
            checks.append(record)
            print("PASS", record, flush=True)
(experiment / "layer_check.json").write_text(json.dumps(checks, indent=2))
