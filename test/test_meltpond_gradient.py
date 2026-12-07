"""Level-ice pond area and its first derivatives for dry and wet ice."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from icepack.columnphysics.icepack_meltpond_lvl import compute_ponds_lvl


class MeltPondGradientTest(unittest.TestCase):
    def test_empty_and_new_pond(self):
        options = {"frzpnd": "hlid", "ktherm": 2, "use_smliq_pnd": False}
        params = dict(puny=1.e-11, hi_min=0.01, rhofresh=1000., rhoi=917., rhos=330.,
                      rhow=1026., Lfresh=334000., kice=2., Timelt=0., Tffresh=273.15,
                      pndaspect=0.8, dpscale=0., gravit=9.81, depressT=0.054, viscosity_dyn=0.001)
        profile = jnp.zeros(7)

        def area(melt):
            return compute_ponds_lvl(
                3600., 0.5, melt, 0., 0., 270., 0., 0., 0.6, 1.2, 0.,
                profile, profile, -3., 1., 0., 0., 0., 0., 0., 0., 0., 0.,
                options, params)[0]

        melt = 0.02
        expected = np.sqrt(0.5 * melt * params["rhoi"] / (params["rhofresh"] * params["pndaspect"]))
        value, derivative = jax.value_and_grad(area)(melt)
        np.testing.assert_allclose(value, expected, rtol=1e-6)
        np.testing.assert_allclose(derivative, expected / (2 * melt), rtol=1e-6)
        value, pull = jax.vjp(area, 0.)
        self.assertEqual(float(value), 0.)
        self.assertEqual(float(pull(jnp.zeros_like(value))[0]), 0.)
        self.assertEqual(float(pull(jnp.ones_like(value))[0]), 0.)
