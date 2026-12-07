"""Derivatives of EVP drag and corner strain at rest and in motion."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from cicecore.cicedyn.dynamics.ice_dyn_shared import dyn_finish, stepu, strain_rates


class EVPNormGradientTest(unittest.TestCase):
    def test_momentum_from_rest(self):
        zero = jnp.zeros((1, 2))
        one = jnp.ones_like(zero)
        fields = dict.fromkeys(("uocn", "vocn", "waterx", "watery", "TbU", "fm",
                                "forcex", "forcey", "uvel_init", "vvel_init", "vvel",
                                "strintx", "strinty", "taubx", "tauby"), zero)
        fields.update(aiX=one, Umassdti=one)

        def velocity(u):
            result = stepu({**fields, "uvel": u}, jnp.zeros((*u.shape, 8)), one, one,
                           jnp.array([[True, False]]), {"rhow": 1.}, {"brlx": 1., "revp": 0.})
            return result["uvel"].sum()

        value, derivative = jax.value_and_grad(velocity)(zero)
        self.assertEqual(float(value), 0.)
        np.testing.assert_array_equal(derivative, one)

    def test_ocean_drag(self):
        # Zero relative speed at an active and a masked point, followed by motion.
        u = jnp.array([0., 0., 3.])
        v = jnp.array([0., 0., 4.])
        zero = jnp.zeros_like(u)
        one = jnp.ones_like(u)
        mask = jnp.array([True, False, True])

        def stress_x(u, v):
            return dyn_finish(u, v, zero, zero, one, zero, one, zero, zero,
                              mask, {"rhow": 1.})[0].sum()

        value, (du, dv) = jax.value_and_grad(stress_x, argnums=(0, 1))(u, v)
        self.assertEqual(float(value), -15.)
        np.testing.assert_allclose(du, [0., 0., -6.8], rtol=1e-6)
        np.testing.assert_allclose(dv, [0., 0., -2.4], rtol=1e-6)

    def test_corner_strain(self):
        one = jnp.ones((2, 2))
        mask = jnp.array([[True, True], [True, False]])

        def deformation(scale):
            return strain_rates(scale * one, 2 * scale * one, one, one, one, one,
                                one, one, mask, {"e_factor": 0.25})[-1].sum()

        self.assertEqual(float(deformation(0.)), 0.)
        self.assertEqual(float(jax.grad(deformation)(0.)), 0.)
        # Away from rest the corner strains are linear in positive scale.
        np.testing.assert_allclose(jax.grad(deformation)(2.), deformation(2.) / 2,
                                   rtol=1e-6)
