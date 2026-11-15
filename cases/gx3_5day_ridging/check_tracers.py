"""Exercise tracer dependencies, empty categories and optional recovery defaults."""
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parents[1]))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import jax.numpy as jnp
import numpy as np
from icepack.columnphysics import icepack_mechred as mechred
from reference import load_baseline

jax.config.update("jax_enable_x64", True)
with gzip.open(experiment / "ridge_input.pkl.gz", "rb") as stream:
    saved = pickle.load(stream)
parameters = jax.tree.map(jnp.asarray, saved[4])
layout, flags, options = (dict(values) for values in saved[5])
flags.update(tr_aero=False, tr_iso=False, tr_pond_lvl=False, tr_pond_topo=False,
             tr_pond_sealvl=False, tr_brine=True, nt_Tsfc=0, nt_qice=1,
             nt_qsno=2, nt_fbri=3, nt_rhos=6, nt_rsnw=7, nt_smice=8)
options.update(nilyr=1, nslyr=1, z_tracers=False, snwredist="ITD", snwgrain=True)
bases = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0),
         (1, 0, 0), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 1, 0))
layout.update(trcr_base=bases, trcr_depend=(0, 1, 2, 1, 0, 1, 2, 2, 2, 1),
              n_trcr_strata=(0, 0, 0, 0, 0, 1, 0, 0, 0, 1),
              nt_strata=((), (), (), (), (), (4,), (), (), (), (3,)))
area = jnp.array([0.3, 0.25, 0.1, 0.05, 0.0])
volume = jnp.array([0.15, 0.5, 0.4, 0.4, 0.0])
snow = jnp.array([0.03, 0.05, 0.03, 0.0, 0.0])
tracers = jnp.broadcast_to(jnp.array([-5., -1.e8, -5.e7, .2, .6, .4, 300., 100., 330., .1])[:, None], (10, 5))
fields = dict(aicen=area, vicen=volume, vsnon=snow, aice0=jnp.array(.3),
              trcrn=tracers, Tf=jnp.array(-1.8), aredistn=jnp.zeros(5), vredistn=jnp.zeros(5))
totals = {name: jnp.array(0.) for name in ("ardg1", "ardg2", "virdg", "msnow_mlt", "esnow_mlt", "mpond")}
totals.update({name: jnp.zeros(5) for name in ("ardg1n", "ardg2n", "virdgn")})
totals.update({name: jnp.zeros(0) for name in ("maero", "miso", "mbio")})
implementations = dict(baseline=load_baseline()["ridge_shift"], candidate=mechred.ridge_shift)
checks = []
for scheme in (0, 1):
    for defaults in (False, True):
        current_flags = dict(flags, tr_brine=defaults)
        current_options = dict(options, krdg_redist=scheme, snwgrain=defaults,
                               snwredist="ITD" if defaults else "none")
        functions = {}
        for mode, shift in implementations.items():
            def evaluate(state, closing, shift=shift):
                distribution = mechred.ridge_itd(state["aice0"], state["aicen"], state["vicen"],
                                                 1, scheme, parameters["mu_rdg"], parameters["puny"])
                return shift(3600., jnp.array([0., .64, 1.39, 2.47, 4.57, 1.e8]),
                             state, layout, current_flags, current_options, parameters,
                             *distribution[:6], closing, jnp.array(0.), totals)
            functions[mode] = jax.jit(evaluate)
        for scenario in ("normal", "no_snow", "empty", "zero_parent", "no_closing", "float32"):
            state = dict(fields)
            closing = jnp.array(0.00001 if scenario != "no_closing" else 0.)
            if scenario == "no_snow":
                state["vsnon"] = jnp.zeros_like(snow)
            elif scenario == "empty":
                state.update(aicen=jnp.zeros_like(area), vicen=jnp.zeros_like(volume),
                             vsnon=jnp.zeros_like(snow), aice0=jnp.array(1.))
            elif scenario == "zero_parent":
                state["trcrn"] = tracers.at[3:5].set(0.)
            elif scenario == "float32":
                state = jax.tree.map(lambda x: x.astype(jnp.float32), state)
            result = {mode: jax.device_get(function(state, closing)) for mode, function in functions.items()}
            exact = True
            max_abs = 0.
            for x, y in zip(jax.tree.leaves(result["baseline"]), jax.tree.leaves(result["candidate"])):
                assert x.dtype == y.dtype
                np.testing.assert_allclose(x, y, rtol=1.e-6 if scenario == "float32" else 1.e-12, atol=1.e-8)
                assert np.all(np.isfinite(y))
                exact &= np.array_equal(x, y)
                if x.size:
                    max_abs = max(max_abs, float(np.max(np.abs(x.astype(float)-y.astype(float)))))
            checks.append(dict(scheme=scheme, optional_defaults=defaults, scenario=scenario,
                               equal=bool(exact), max_abs=max_abs, finite=True,
                               failure_equal=bool(np.array_equal(result["baseline"][-1], result["candidate"][-1]))))
        print("PASS scheme", scheme, "defaults", defaults, flush=True)
(experiment / "tracer_check.json").write_text(json.dumps(checks, indent=2))
print("PASS", len(checks), "tracer scenarios; exact", sum(row["equal"] for row in checks), flush=True)
