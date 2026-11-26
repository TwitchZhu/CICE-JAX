"""Packing edge cases with a small cell operator; physics is checked by gx3."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from icepack.columnphysics import icepack_therm_vertical as vertical


class Therm1PackingTest(unittest.TestCase):
    def test_sparse_empty_multibatch_and_padding_preserve_values_and_gradients(self):
        def cell_step(dt, yday, cell, options, parameters, *unused):
            options = dict(options)
            active = jnp.any(cell["aicen_init"] > parameters["puny"])
            vertical_value = jnp.where(active, cell["aice"] ** 2, 0.)
            if options.get("therm1_skip_vertical", False):
                vertical_value = 0.
            result = dict(cell, flux=cell["aice"] + dt + vertical_value)
            return result, active & (vertical_value > 10), jnp.asarray(False)

        with patch.object(vertical, "_icepack_step_therm1", cell_step):
            for mask in ([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
                         [0, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 1], [1, 1, 1, 1, 1, 1]):
                with self.subTest(mask=mask):
                    vertical._icepack_step_therm1_batch.clear_cache()
                    fields = dict(aice=jnp.arange(6., dtype=jnp.float32),
                                  aicen_init=jnp.asarray(mask)[:, None],
                                  empty=jnp.zeros((6, 0, 2)))
                    parameters = dict(puny=1e-11)
                    def run(values, capacity, coalesce_background=False, group_size=4):
                        return vertical._icepack_step_therm1_batch(
                            2., 1., dict(fields, aice=values),
                            (("therm1_active_capacity", capacity),
                             ("therm1_coalesce_background", coalesce_background),
                             ("therm1_background_group_size", group_size)), parameters)
                    expected = run(fields["aice"], 0)
                    full_grad = jax.grad(lambda x: jnp.sum(run(x, 0)[0]["flux"]))(fields["aice"])
                    configurations = ((2, False, 4), (4, False, 4), (1, True, 1),
                                      (1, True, 2), (1, True, 4), (2, True, 4), (4, True, 4))
                    for capacity, coalesce_background, group_size in configurations:
                        with self.subTest(capacity=capacity, coalesce_background=coalesce_background,
                                          group_size=group_size):
                            actual = run(fields["aice"], capacity, coalesce_background, group_size)
                            for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
                                np.testing.assert_array_equal(left, right)
                            gradient = jax.grad(lambda x: jnp.sum(
                                run(x, capacity, coalesce_background, group_size)[0]["flux"]))
                            np.testing.assert_array_equal(full_grad, gradient(fields["aice"]))
        vertical._icepack_step_therm1_batch.clear_cache()


if __name__ == "__main__":
    unittest.main()
