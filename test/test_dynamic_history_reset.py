"""Dynamic-history resets preserve snapshots and independent JAX updates."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from cicecore.cicedyn.general import ice_flux, ice_step_mod


class DynamicHistoryResetTest(unittest.TestCase):
    reset = staticmethod(ice_flux.init_history_dyn)

    def test_grid_variants_age_snapshots_and_immutable_aliases(self):
        horizontal = (
            "sig1", "sig2", "taubxU", "taubyU", "strocnxU", "strocnyU",
            "strairxU", "strairyU", "strtltxU", "strtltyU", "strintxU", "strintyU",
            "dardg1dt", "dardg2dt", "dvirdgdt", "opening", "fmU",
        )
        categories = ("ardgn", "vrdgn", "aparticn", "aredistn", "vredistn",
                      "dardg1ndt", "dardg2ndt", "dvirdgndt", "araftn", "vraftn")
        staggered = tuple(prefix+point for point in ("E", "N") for prefix in (
            "taubx", "tauby", "strocnx", "strocny", "strairx", "strairy",
            "strtltx", "strtlty", "strintx", "strinty", "fm", "Tb"))
        for grid in ("B", "C", "CD"):
            for age in (False, True):
                with self.subTest(grid=grid, age=age):
                    flux = {name:jnp.full((2, 3), 7., dtype=jnp.float32) for name in horizontal}
                    flux.update({name:jnp.full((2, 3, 5), 8., dtype=jnp.float32) for name in categories})
                    flux.update({name:jnp.full((3, 4), 9., dtype=jnp.float32) for name in staggered})
                    # Different dtype with the same shape must not share an incompatible zero.
                    flux["sig2"] = jnp.full((2, 3), 4, dtype=jnp.int32)
                    flux["krdgn"] = jnp.full((2, 3, 5), -1., dtype=jnp.float32)
                    for name in ("daidtd", "dvidtd", "dvsdtd", "dagedtd", "untouched"):
                        flux[name] = jnp.full((2, 3), -4., dtype=jnp.float32)
                    ice = {name:jnp.full((2, 3), 3., dtype=jnp.float32)
                           for name in ("divu", "shear", "vort", "strength", "aice", "vice", "vsno")}
                    ice["trcr"] = jnp.arange(12., dtype=jnp.float32).reshape(2, 3, 2)
                    tree = {"state":{"ice_flux":flux, "ice_state":ice}}
                    before = jax.device_get(tree)
                    static = {"icepack_tracers":{"tr_iage":age, "nt_iage":1},
                              "ice_dyn_shared":{"grid_ice":grid}}
                    output = self.reset(tree, static)["state"]
                    for name in horizontal + categories + (staggered if grid != "B" else ()):
                        np.testing.assert_array_equal(output["ice_flux"][name], np.zeros_like(flux[name]))
                        self.assertEqual(output["ice_flux"][name].dtype, flux[name].dtype)
                    for name in ("divu", "shear", "vort", "strength"):
                        np.testing.assert_array_equal(output["ice_state"][name], 0.)
                    for name, source in (("daidtd", "aice"), ("dvidtd", "vice"), ("dvsdtd", "vsno")):
                        np.testing.assert_array_equal(output["ice_flux"][name], ice[source])
                    np.testing.assert_array_equal(output["ice_flux"]["dagedtd"],
                                                  ice["trcr"][:, :, 1] if age else flux["dagedtd"])
                    np.testing.assert_array_equal(output["ice_flux"]["krdgn"], 1.)
                    np.testing.assert_array_equal(output["ice_flux"]["untouched"], -4.)
                    output["ice_flux"]["sig1"] = output["ice_flux"]["sig1"].at[0, 0].set(123.)
                    np.testing.assert_array_equal(output["ice_flux"]["taubxU"], 0.)
                    np.testing.assert_array_equal(output["ice_state"]["divu"], 0.)
                    for old, current in zip(jax.tree.leaves(before), jax.tree.leaves(jax.device_get(tree))):
                        np.testing.assert_array_equal(old, current)


class CompiledDynamicHistoryResetTest(DynamicHistoryResetTest):
    @staticmethod
    def reset(tree, static):
        state = dict(tree["state"])
        flags = static["icepack_tracers"]
        updates = ice_step_mod._dynamic_history_compiled(
            state["ice_state"], state["ice_flux"], static["ice_dyn_shared"]["grid_ice"],
            bool(flags["tr_iage"]), int(flags["nt_iage"]))
        for name, changes in updates.items():
            state[name] = {**state[name], **changes}
        return {**tree, "state": state}


if __name__ == "__main__":
    unittest.main()
