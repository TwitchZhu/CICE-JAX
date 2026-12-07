"""Remap quadrature preserves constant dependent tracers and zero fluxes."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from cicecore.cicedyn.dynamics.ice_transport_driver import _transport_remap
from cicecore.cicedyn.dynamics.ice_transport_remap import transport_integrals


class RemapIntegralTest(unittest.TestCase):
    def test_checkpointed_categories_match_forward_and_pullback(self):
        rng = np.random.default_rng(135)
        shape = (10, 8)
        grid = {name: jnp.ones(shape) for name in (
            "hm", "dxU", "dyU", "HTN", "HTE", "earea", "narea", "tarear", "tarea")}
        grid["hm"] = grid["hm"].at[3, 2].set(0.)
        area = jnp.asarray(rng.uniform(.05, .16, (*shape, 5))).at[3, 2].set(0.)
        ice = dict(aice0=1 - area.sum(axis=-1), aicen=area,
                   vicen=area * rng.uniform(.5, 2., area.shape),
                   vsnon=area * rng.uniform(.05, .3, area.shape),
                   trcrn=jnp.asarray(rng.uniform(.1, 2., (*shape, 3, 5))),
                   uvel=jnp.asarray(rng.uniform(-.1, .1, shape)),
                   vvel=jnp.asarray(rng.uniform(-.1, .1, shape)))
        seed = {key: jnp.asarray(rng.normal(size=ice[key].shape), dtype=ice[key].dtype)
                for key in ("aice0", "aicen", "vicen", "vsnon", "trcrn")}

        def remap(inputs, checkpoint):
            fields, failed, conservation = _transport_remap(
                inputs, grid, dict(puny=1e-11, rhos=1., Lfresh=1.), jnp.arange(10), .1,
                ((1, 8, 1, 6), 1, 8, "cyclic", "tripole"), "B", True, 1, 1,
                (1, 1, 2, 3, 1), (0, 0, 1, 3, 0), (True, False, True, False, False),
                checkpoint_categories=checkpoint)
            return fields, (failed, conservation)

        results = []
        for checkpoint in (False, True):
            fields, backward, status = jax.vjp(lambda x: remap(x, checkpoint), ice, has_aux=True)
            gradient, = backward(seed)
            results.append((fields, gradient, status))
        reference, actual = results
        rtol, atol = (1e-10, 1e-11) if area.dtype == jnp.float64 else (3e-5, 3e-6)
        for expected, value in zip(jax.tree.leaves(reference), jax.tree.leaves(actual)):
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_allclose(value, expected, rtol=rtol, atol=atol)
        for name in ("uvel", "vvel"):
            self.assertGreater(float(jnp.max(jnp.abs(actual[1][name]))), 0.)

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
