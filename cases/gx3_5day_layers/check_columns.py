"""Compare real column solvers across surface states, forcing and coupling modes."""
import json
from itertools import product
import os
from pathlib import Path
import pickle
import sys
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parents[1]))
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from icepack.columnphysics import icepack_therm_mushy as mushy
from icepack.columnphysics import icepack_mushy_physics as physics
from reference import load_baseline

jax.config.update("jax_enable_x64", True)
with zipfile.ZipFile(experiment.parent / "gx3_5day_therm1/archive/therm1_input.zip") as archive:
    with archive.open("therm1_input.pkl") as stream:
        values = list(pickle.load(stream))
parameters = jax.tree.map(jnp.asarray, values[13])
NAMES = ("two_stage_solver_snow", "two_stage_solver_nosnow")
original_globals = next(iter(load_baseline().values())).__globals__
baseline = {name: original_globals[name] for name in NAMES}
rows = []
for snow, name in zip((True, False), NAMES):
    for semi_implicit, axis_name in product((False, True), (None, "columns")):
        options = dict(semi_implicit_Tsfc=semi_implicit, profile_picard=True, picard_axis_name=axis_name)
        temperatures = jnp.array([-15., -5., -.5, 0., -15., -5., -.5, 0.])
        heat_fluxes = jnp.array([-100., -100., -100., -100., 200., 200., 200., 200.])
        def run(function, surface, heat_flux):
            zSin = jnp.full((7,), 5.)
            zTin = jnp.linspace(-10., -2., 7)
            zTsn = jnp.full((1,), -10.)
            zqin = physics.icepack_enthalpy_mush_jax(zTin, zSin, parameters)
            zqsn = physics.icepack_enthalpy_snow_jax(zTsn, parameters)
            phi = physics.icepack_mushy_liquid_fraction_jax(zTin, zSin, parameters)
            km = physics.conductivity_mush_array_jax(zqin, zSin, parameters)
            ks = physics.conductivity_snow_array_jax((1,), parameters)
            coupled = (dict(fsurf_cpl=heat_flux, flat_cpl=jnp.asarray(-5.),
                            dfsurfdTs_cpl=jnp.asarray(-8.), dflatdTs_cpl=jnp.asarray(-.5))
                       if semi_implicit else None)
            return function(
                surface, zqsn, zqin, zSin, zTin, zTsn, phi,
                jnp.asarray(3600.), jnp.asarray(.3), jnp.asarray(.1 if snow else 0.), km, ks,
                jnp.zeros((7,)), jnp.zeros((1,)), jnp.asarray(-1.8), jnp.asarray(0.),
                jnp.maximum(heat_flux, 0.), jnp.asarray(1.3), 250. + heat_flux,
                jnp.asarray(263.15), jnp.asarray(.002), jnp.asarray(10.), jnp.asarray(25000.),
                physics.enthalpy_brine_jax(jnp.asarray(0.), parameters),
                physics.enthalpy_brine_jax(jnp.asarray(-1.8), parameters),
                jnp.asarray(0.), jnp.asarray(34.), jnp.zeros((8,)), jnp.zeros((7,)),
                jnp.asarray(0.), options, parameters, coupled)
        outputs = []
        for function in (baseline[name], getattr(mushy, name)):
            outputs.append(jax.device_get(jax.jit(jax.vmap(
                lambda ts, heat: run(function, ts, heat), axis_name=axis_name))(temperatures, heat_fluxes)))
        differences = []
        for field, (left, right) in enumerate(zip(*outputs)):
            assert np.all(np.isfinite(right)), (name, field)
            if field >= len(outputs[0]) - 2:
                np.testing.assert_array_equal(left, right)
            else:
                np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-8)
            differences.append(dict(field=field, exactly_equal=bool(np.array_equal(left, right)),
                                    max_abs=float(np.max(np.abs(left.astype(float)-right.astype(float))))))
        row = dict(snow=snow, semi_implicit=semi_implicit, axis_name=axis_name, columns=8,
                   converged=outputs[1][-1].tolist(), iterations=outputs[1][-2].tolist(),
                   differences=differences)
        rows.append(row)
        print(name, "semi_implicit", semi_implicit, "axis", axis_name, "PASS", flush=True)
(experiment / "column_check.json").write_text(json.dumps(rows, indent=2))
