"""Check the per-column boundary inputs of the mixed-snow Picard batch."""

import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from icepack.columnphysics import icepack_therm_mushy as mushy


class Therm1PicardMergeTest(unittest.TestCase):
    def test_mixed_columns_preserve_first_solve_coupled_fluxes(self):
        def picard_solver(lsnow, lcold, Tsf, *args, **kwargs):
            coupled = args[-1]
            fsurf = coupled["fsurf_cpl"]
            flat = coupled["flat_cpl"]
            zero = jnp.zeros_like(Tsf)
            return (Tsf, *([zero] * 6), fsurf - 1.0, *([zero] * 4),
                    flat, fsurf, jnp.asarray(True))

        def column(solver, surface, snow):
            scalar = jnp.asarray(1.0)
            ice = jnp.ones(2)
            snow_layer = jnp.ones(1)
            return solver(
                Tsf=surface, zqsn=snow_layer, zqin=ice, zSin=ice * 5, zTin=ice,
                zTsn=snow_layer, phi=ice, dt=scalar, hilyr=scalar, hslyr=snow,
                km=ice, ks=snow_layer, Iswabs=ice, Sswabs=snow_layer, Tbot=scalar,
                fswint=scalar, fswsfc=scalar, rhoa=scalar, flw=scalar, potT=scalar,
                Qa=scalar, shcoef=scalar, lhcoef=scalar, qpond=scalar, qocn=scalar,
                Spond=scalar, sss=scalar, q=ice, dSdt=ice, w=scalar,
                options={"semi_implicit_Tsfc": True}, parameters={},
                coupled={"fsurf_cpl": scalar, "flat_cpl": scalar,
                         "dfsurfdTs_cpl": 2 * scalar, "dflatdTs_cpl": -scalar},
                picard_active=True)

        surface = jnp.array([1.0, 1.0, -10.0, -10.0])
        snow = jnp.array([True, False, True, False])
        with patch.object(mushy, "picard_solver", picard_solver):
            mixed = jax.vmap(lambda ts, has_snow: column(
                lambda **inputs: mushy._two_stage_solver(has_snow, **inputs), ts, has_snow))(
                    surface, snow)
            melting_ice = mushy.liquidus_temperature_mush_jax(jnp.asarray(5.0))
            np.testing.assert_allclose(mixed[0], [0.0, melting_ice, -10.0, -10.0])
            np.testing.assert_allclose(mixed[13], [1.0, 1.0 + 2.0 * (melting_ice - 1.0), 1.0, 1.0])
            np.testing.assert_array_equal(mixed[-1], np.ones(4, dtype=bool))
