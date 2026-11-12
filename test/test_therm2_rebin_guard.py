"""Exercise actual rebin transfers and gradients with a batch-wide guard."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from icepack.columnphysics.icepack_itd import rebin_jax


class Therm2RebinGuardTest(unittest.TestCase):
    def test_empty_stationary_and_cascading_transfers(self):
        layout = dict(trcr_base=((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
                      n_trcr_strata=(0, 0, 0), nt_strata=((), (), ()),
                      trcr_depend=(0, 1, 2))
        flags = dict(nt_Tsfc=0, tr_brine=False)
        options = dict(snwredist="none", snwgrain=False)
        parameters = dict(puny=1e-7)
        bounds = jnp.array([0., 1., 2., 100.])
        tracers = jnp.arange(36., dtype=jnp.float32).reshape(4, 3, 3) / 8
        patterns = (
            (jnp.zeros((4, 3)), jnp.ones((4, 3))),
            (jnp.full((4, 3), .125), jnp.tile(jnp.array([.5, 1.5, 3.]), (4, 1))),
            (jnp.array([[.125, .125, .125], [.25, 0., 0.],
                        [0., 0., .25], [.125, .125, .125]]),
             jnp.array([[3.5, 1.5, 3.], [4., 1.5, 3.],
                        [.5, 1.5, .5], [.5, .5, 3.]])),
        )
        for area, thickness in patterns:
            volume = area * thickness
            snow = area * .125

            def run(values, guarded):
                axis = "cells" if guarded else None
                return jax.vmap(lambda a, t, v, s: rebin_jax(
                    a, t, v, s, bounds, jnp.asarray(-1.8), layout,
                    flags, options, parameters, static_tracers=True,
                    axis_name=axis), axis_name=axis)(area, values, volume, snow)

            reference = jax.jit(lambda values: run(values, False))(tracers)
            candidate = jax.jit(lambda values: run(values, True))(tracers)
            for left, right in zip(reference, candidate):
                np.testing.assert_array_equal(left, right)
            for initial, final in ((area, candidate[0]), (volume, candidate[2]),
                                   (snow, candidate[3])):
                np.testing.assert_allclose(initial.sum(-1), final.sum(-1), rtol=1e-6)
            self.assertFalse(np.any(candidate[-1]))
            reference_grad = jax.grad(lambda values: jnp.sum(run(values, False)[1]))(tracers)
            candidate_grad = jax.grad(lambda values: jnp.sum(run(values, True)[1]))(tracers)
            np.testing.assert_array_equal(reference_grad, candidate_grad)


if __name__ == "__main__":
    unittest.main()
