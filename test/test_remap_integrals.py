"""Remap quadrature preserves constant dependent tracers and zero fluxes."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from cicecore.cicedyn.dynamics.ice_transport_remap import transport_integrals


class RemapIntegralTest(unittest.TestCase):
    def test_constant_dependency_chain_and_clipped_sources(self):
        shape = (3, 4)
        mass = jnp.arange(1, 13, dtype=jnp.float32).reshape(shape)
        zeros = jnp.zeros_like(mass)
        centers = jnp.broadcast_to(jnp.array([2., 3., 5.]), shape + (3,))
        slopes = jnp.zeros_like(centers)
        coordinates = jnp.zeros(shape + (6, 3))
        source_i = jnp.broadcast_to(jnp.array([-2, 0, 1, 2, 3, 4]), shape + (6,))
        source_j = jnp.broadcast_to(jnp.array([0, -1, 2, 3, 4, 5]), shape + (6,))
        area = jnp.broadcast_to(jnp.array([.25, -.125, 0., .125, -.25, .25]), shape + (6,))
        geometry = coordinates, coordinates, source_i, source_j, area
        compiled = jax.jit(transport_integrals, static_argnames=("tracer_type", "depend"))
        mass_flux, tracer_flux = compiled(mass, zeros, zeros, centers, slopes, slopes,
                                         geometry, (1, 2, 3), (0, 1, 2))
        expected = np.sum(np.asarray(mass)[np.clip(source_i, 0, 2), np.clip(source_j, 0, 3)]
                          * np.asarray(area), axis=-1)
        np.testing.assert_allclose(mass_flux, expected, rtol=2.e-6, atol=1.e-6)
        for n, factor in enumerate((2., 6., 30.)):
            np.testing.assert_allclose(tracer_flux[..., n], expected * factor,
                                       rtol=2.e-6, atol=1.e-5)
        zero_geometry = (*geometry[:4], jnp.zeros_like(area))
        outputs = compiled(mass, zeros, zeros, centers, slopes, slopes,
                           zero_geometry, (1, 2, 3), (0, 1, 2))
        for value in outputs:
            np.testing.assert_array_equal(value, 0.)

    def test_water_and_empty_tracer_layout(self):
        mass = jnp.ones((2, 3))
        zeros = jnp.zeros_like(mass)
        coordinates = jnp.zeros((2, 3, 1, 3))
        source = jnp.zeros((2, 3, 1), dtype=jnp.int32)
        area = jnp.ones((2, 3, 1))
        geometry = coordinates, coordinates, source, source, area
        compiled = jax.jit(transport_integrals, static_argnames=("tracer_type", "depend"))
        water_flux, absent = compiled(mass, zeros, zeros, None, None, None, geometry, (), ())
        self.assertIsNone(absent)
        np.testing.assert_allclose(water_flux, 1., rtol=2.e-6)
        empty = jnp.empty((2, 3, 0))
        empty_flux, tracers = compiled(mass, zeros, zeros, empty, empty, empty, geometry, (), ())
        np.testing.assert_array_equal(empty_flux, water_flux)
        self.assertEqual(tracers.shape, (2, 3, 0))


if __name__ == "__main__":
    unittest.main()
