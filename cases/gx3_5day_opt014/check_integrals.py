"""Check all remap tracer dependency kinds, empty tracers, and water fluxes."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.dynamics import ice_transport_remap
from reference import load_baseline

jax.config.update("jax_enable_x64", True)
experiment = Path("cases/gx3_5day_opt014")
namespace = dict(ice_transport_remap.__dict__)
exec(compile((experiment / "candidate_integrals.txt").read_text(), "candidate_integrals.txt", "exec"), namespace)
functions = {mode: jax.jit(function, static_argnames=("tracer_type", "depend"))
             for mode, function in (("baseline", load_baseline()), ("candidate", namespace["transport_integrals"]))}
rng = np.random.default_rng(20261117)
shape = (5, 6)
geometry = tuple(jnp.asarray(value) for value in (
    rng.uniform(-0.5, 0.5, shape + (6, 3)), rng.uniform(-0.5, 0.5, shape + (6, 3)),
    rng.integers(-1, 6, shape + (6,)), rng.integers(-1, 7, shape + (6,)),
    rng.uniform(-1, 1, shape + (6,))))
result = []
for scenario, types, parents in (
    ("mixed_dependencies", (1, 1, 2, 1, 3, 2), (0, 0, 1, 0, 3, 4)),
    ("independent", (1,) * 9, (0,) * 9),
    ("empty", (), ()), ("water", (), ()), ("zero_area", (1, 2, 3), (0, 1, 2)),
):
    mass = tuple(jnp.asarray(rng.uniform(0.1, 2, shape)) for _ in range(3))
    tracers = (None,) * 3 if scenario == "water" else tuple(
        jnp.asarray(rng.uniform(-1, 2, shape + (len(types),))) for _ in range(3))
    current_geometry = geometry if scenario != "zero_area" else (*geometry[:4], jnp.zeros_like(geometry[4]))
    outputs = [jax.device_get(function(*mass, *tracers, current_geometry, types, parents))
               for function in functions.values()]
    assert jax.tree.structure(outputs[0]) == jax.tree.structure(outputs[1])
    for left, right in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1])):
        np.testing.assert_array_equal(left, right)
        assert np.all(np.isfinite(right))
        if scenario == "zero_area":
            np.testing.assert_array_equal(right, 0.)
    result.append(dict(scenario=scenario, exact=True))
    print("PASS", scenario, flush=True)
(experiment / "integral_check.json").write_text(json.dumps(result, indent=2))
