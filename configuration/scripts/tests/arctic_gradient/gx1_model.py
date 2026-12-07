"""The Arctic effective-thickness objective and its discrete adjoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from cicecore.cicedyn.general import ice_flux, ice_forcing, ice_init, ice_step_mod
from cicecore.cicedyn.infrastructure import ice_domain
from cicecore.cicedyn.infrastructure.comm.serial.ice_boundary import ice_halo_update_jax
from cicecore.cicedyn.infrastructure.ice_grid import grid_average_X2Y_jax
from cicecore.drivers.standalone.cice import CICE_RunMod as driver
from cicecore.drivers.standalone.cice.CICE_InitMod import CICE_Initialize
from cicecore.drivers.standalone.cice.CICE_JAXState import pack_initial_state
from cicecore.shared import ice_calendar, ice_init_column
from icepack.columnphysics import icepack_itd
from icepack.columnphysics.icepack_mushy_physics import enthalpy_of_melting_jax, icepack_enthalpy_mush_jax


AMPLITUDES = {
    "aicen": (0.001, 0.0003, 0.0001), "H": (0.01, 0.003, 0.001),
    "Hs": (0.01, 0.003, 0.001), "uvel": (0.01, 0.003, 0.001),
    "vvel": (0.01, 0.003, 0.001), "qice": (10000., 3000., 1000.),
}
ONE_SIDED = {"aicen", "H", "Hs"}
FAILURES = ("therm1_failed", "therm2_failed", "bgc_failed", "remap_failed",
            "remap_conservation_failed", "ridge_failed", "snow_mass_error", "snow_energy_error")


@jax.jit
def failed(status):
    return jnp.any(jnp.stack([jnp.any(status[name]) for name in FAILURES]))


def replace_fields(state, updates):
    result = dict(state)
    for group in {group for group, name in updates}:
        result[group] = dict(state[group])
    for (group, name), value in updates.items():
        result[group][name] = value
    return result


class GX1Model:
    def __init__(self, grid_name="gx1"):
        expected_shape = {"gx1": (320, 384), "gx3": (100, 116)}[grid_name]
        ice_init.input_data.__defaults__ = ("ice_in",)
        ice_domain.init_domain_blocks.__defaults__ = ("ice_in",)
        ice_init_column.input_zbgc.__defaults__ = ("ice_in",)
        ice_step_mod.RADIATION_BATCH_SIZE = 16384
        ice_step_mod.PICARD_BATCH_STOP = ice_step_mod.THERM2_BATCH_JIT = True
        ice_step_mod.RIDGE_BATCH_JIT = ice_step_mod.RIDGE_BATCH_STOP = True
        ice_step_mod.THERM2_REBIN_GUARD = True
        icepack_itd.CLEANUP_CATEGORY_UNROLL = 5
        icepack_itd.REBIN_STATIC_TRACERS = True
        CICE_Initialize()
        self.steps = int(ice_calendar.npt)
        if self.steps not in ((1, 10, 100) if grid_name == "gx3" else (100,)):
            raise ValueError(f"Unsupported {grid_name} gradient window: {self.steps} steps")
        if self.steps == 1:
            # Preserve the active Picard groups; compile one background group at a time.
            ice_step_mod.THERM1_BACKGROUND_GROUP_SIZE = 1
        self.base, self.static = pack_initial_state()
        self.static["gradient_column_batch"] = 725 if grid_name == "gx3" else 1024
        self.static["checkpoint_remap_categories"] = True
        self.static["ice_dyn_shared"]["checkpoint_blocks"] = True
        self.state = self.base["state"]
        self.grid = self.base["constants"]["ice_grid"]
        dims = self.static["ice_domain_size"]
        self.bounds = dims["physical_bounds"]
        ilo, ihi, jlo, jhi = self.bounds
        cells_count = (ihi - ilo + 1) * (jhi - jlo + 1)
        batch, group = ice_step_mod.therm1_batch_layout(cells_count)
        self.batches = dict(physical_cells=cells_count, therm1_active_cells=batch,
                            therm1_background_cells=batch * group,
                            radiation_categories=ice_step_mod.RADIATION_BATCH_SIZE,
                            gradient_column_cells=self.static["gradient_column_batch"],
                            remap_categories_per_batch=1)
        print(f"Column batches: {self.batches}", flush=True)
        self.cells = (slice(ilo, ihi + 1), slice(jlo, jhi + 1))
        flags = self.static["icepack_tracers"]
        options = self.static["icepack_parameters"]
        if ((ihi - ilo + 1, jhi - jlo + 1, dims["ncat"], dims["nilyr"]) != (*expected_shape, 5, 7)
                or ice_calendar.dt != 3600 or ice_calendar.idate0 != 20050101
                or ice_calendar.istep1 != 1 or ice_calendar.msec != 3600
                or ice_init.fyear_init != 2005 or ice_init.atm_data_type.strip() != "JRA55"
                or ice_init.ocn_data_type.strip() != "default" or ice_init.kdyn != 1
                or Path(ice_init.ice_ic.strip()).name != f"iced_{grid_name}_v6.2005-01-01.nc"
                or any(flags[name] for name in ("tr_iso", "tr_aero", "tr_zaero"))
                or options["skl_bgc"] or options["z_tracers"]):
            raise ValueError(f"Expected the January 2005 {grid_name} EVP/JRA55 standalone configuration")

        # Load prescribed weather once on the host. Apply its ice-area temperature
        # cap separately along every trajectory, including the first step.
        self.weather, self.calendar = [], []
        try:
            for index in range(self.steps):
                if index:
                    ice_calendar.advance_timestep()
                ice_forcing.get_forcing_atmo(defer_ice_correction=True)
                self.weather.append(np.stack([getattr(ice_flux, n) for n in driver._ATMOSPHERE_FIELDS]))
                self.calendar.append(dict(self.static["ice_calendar"], yday=float(ice_calendar.yday),
                                          msec=int(ice_calendar.msec), istep1=int(ice_calendar.istep1)))
        finally:
            ice_forcing.close_forcing()
        days, seconds = divmod(self.steps * 3600, 86400)
        if (ice_calendar.myear, ice_calendar.mmonth, ice_calendar.mday, ice_calendar.msec) != (2005, 1, 1 + days, seconds):
            raise ValueError("Unexpected terminal calendar")

        cells = self.cells
        ocean = np.asarray(self.grid["tmask"][cells], dtype=bool)
        region = ocean & (np.asarray(self.grid["TLAT"][cells]) >= np.deg2rad(66.56))
        area = np.where(region, np.asarray(self.grid["tarea"][cells]), 0.)
        if not region.any() or not np.all(area[region] > 0):
            raise ValueError("Invalid Arctic ocean area")
        self.weight = jnp.asarray(area / area.sum())
        ice = self.state["ice_state"]
        a = ice["aicen"][cells]
        self.h = ice["vicen"][cells] / jnp.where(a > 0, a, 1.)
        self.hs = ice["vsnon"][cells] / jnp.where(a > 0, a, 1.)
        self.qslice = slice(flags["nt_qice"], flags["nt_qice"] + 7)
        salinity = ice["trcrn"][cells][:, :, flags["nt_sice"]:flags["nt_sice"] + 7, :]
        q = ice["trcrn"][cells][:, :, self.qslice, :]
        params = self.base["parameters"]["icepack_parameters"]
        melt = enthalpy_of_melting_jax(salinity, params)
        cold = icepack_enthalpy_mush_jax(self.base["parameters"]["icepack_therm_shared"]["Tmin"],
                                        salinity, params)
        self.zeros = {name: jnp.zeros_like(a) for name in ("aicen", "H", "Hs")}
        self.zeros.update(uvel=jnp.zeros_like(a[..., 0]), vvel=jnp.zeros_like(a[..., 0]),
                          qice=jnp.zeros_like(q))
        puny = float(self.base["parameters"]["icepack_parameters"]["puny"])
        active = ocean[..., None] & (np.asarray(a) > puny) & (np.asarray(self.h) > 0)
        edges = np.asarray(self.state["ice_arrays_column"]["hin_max"])
        upper = np.r_[edges[1:-1], np.inf]
        # Reserve room for normalized Gaussian components up to 8 RMS. Each
        # generated direction is checked against the same limit before use.
        room = 1 - np.sum(np.asarray(a), axis=-1)
        active_u = grid_average_X2Y_jax("S", ice["aice"], "T", jnp.zeros_like(ice["uvel"]),
                                        "U", self.grid, self.bounds)
        u_mask = np.asarray(self.grid["umask"][cells]) & (np.asarray(active_u[cells]) > puny)
        self.masks = {
            "aicen": active & (room > 0.008 * active.sum(axis=-1))[..., None],
            "H": active & (np.asarray(self.h) >= edges[:-1]) & (np.asarray(self.h) + 0.08 < upper),
            "Hs": active & (np.asarray(ice["vsnon"][cells]) > puny),
            "uvel": u_mask, "vvel": u_mask,
            "qice": (active[:, :, None, :] & (np.asarray(q) + 80000 < np.asarray(melt))
                     & (np.asarray(q) - 80000 > np.asarray(cold))),
        }
        if not all(mask.any() for mask in self.masks.values()):
            raise ValueError("Empty initial control mask")
        self.reset_flux = driver._RESET_FLUX_FIELDS
        if ice_flux.send_i2x_per_cat:
            self.reset_flux += ("fswthrun_ai",)

    def initial(self, delta):
        # Use increments about the packed state to preserve the original volume
        # exactly at zero perturbation, including roundoff and empty categories.
        ice = dict(self.state["ice_state"])
        cells = self.cells
        da = delta["aicen"]
        a = ice["aicen"][cells] + da
        ice["aicen"] = ice["aicen"].at[cells].add(da)
        ice["vicen"] = ice["vicen"].at[cells].add(da * self.h + a * delta["H"])
        ice["vsnon"] = ice["vsnon"].at[cells].add(da * self.hs + a * delta["Hs"])
        ice["trcrn"] = ice["trcrn"].at[cells + (self.qslice, slice(None))].add(delta["qice"])
        for name in ("uvel", "vvel"):
            ice[name] = ice_halo_update_jax(ice[name].at[cells].add(delta[name]), "U", "vector",
                                            self.static, self.base["constants"]["ice_boundary"]["iglob"])
        tree = {**self.base, "state": {**self.state, "ice_state": ice}}
        return ice_step_mod.update_state(tree, self.static, 3600.)["state"]

    def forcing(self, tree, index):
        state = tree["state"]
        flux, bgc = state["ice_flux"], state["ice_flux_bgc"]
        temperature = (flux["Tair"], flux["potT"], state["ice_state"]["aice"],
                       self.grid["hm"], self.base["parameters"]["icepack_parameters"]["Tffresh"])
        flux_updates, bgc_updates = driver._forcing_prepare_compiled(
            {key: flux[key] for key in self.reset_flux},
            {key: bgc[key] for key in driver._RESET_BGC_FIELDS},
            temperature, self.bounds, jnp.asarray(self.weather[index]))
        state = {**state, "ice_flux": {**flux, **flux_updates}, "ice_flux_bgc": {**bgc, **bgc_updates}}
        return {**tree, "state": state}

    def step(self, state, index, call_process=driver._call_process):
        tree = call_process(self.forcing, {**self.base, "state": state}, index)
        static = {**self.static, "ice_calendar": self.calendar[index]}
        return driver.ice_step(tree, static, call_process=call_process)["state"]

    def objective(self, volume):
        hi = jnp.sum(volume[self.cells], axis=-1)
        return jnp.sum(jnp.where(self.weight > 0, self.weight * hi, 0.))

    def forecast(self, delta):
        state = self.initial(delta)
        for index in range(self.steps):
            state = self.step(state, index)
            if bool(failed(state["ice_step_mod"])):
                return np.nan, index + 1
        value = float(self.objective(state["ice_state"]["vicen"]))
        return value, 0 if np.isfinite(value) else self.steps

    def changed(self, state):
        return {(group, name): value for group, fields in state.items() for name, value in fields.items()
                if value is not self.state[group].get(name)}

    def reverse_step(self, state, index, adjoint):
        # Keep overwritten primal fields in host RAM. Only one physics process
        # needs a device-side reverse tape at a time.
        tape = []

        def record(function, tree, *args, **kwargs):
            out = function(tree, *args, **kwargs)
            previous = {}
            for group, fields in out["state"].items():
                for name, new in fields.items():
                    old = tree["state"][group].get(name)
                    if new is not old:
                        baseline = self.state[group].get(name)
                        previous[group, name] = old if old is baseline or old is None else np.asarray(old)
            tape.append((function, args, kwargs, previous))
            return out

        state = self.step(state, index, record)
        while tape:
            function, args, kwargs, previous = tape.pop()
            outputs = {key: adjoint.pop(key) for key in previous if key in adjoint}
            # Baseline leaves already live on device; preserve their identity for changed().
            state = replace_fields(state, {key: jax.device_put(v) if isinstance(v, np.ndarray) else v
                                           for key, v in previous.items()})
            for (group, name), old in previous.items():
                if old is None:
                    del state[group][name]
            if not outputs:
                continue
            inputs = {key: v for key, v in self.changed(state).items() if v.dtype.kind == "f"}

            def transition(fields):
                tree = {**self.base, "state": replace_fields(state, fields)}
                out = function(tree, *args, **kwargs)["state"]
                return {key: out[key[0]][key[1]] for key in outputs}

            if self.steps == 1:
                print(f"Reverse process: {function.__name__}", flush=True)
                if function is ice_step_mod.step_therm1:
                    jax.clear_caches()
            _, backward = jax.vjp(transition, inputs)
            gradient, = backward(outputs)
            keys = list(gradient)
            if keys:
                if self.steps == 1:
                    nan_fields = np.asarray(jnp.stack([jnp.any(jnp.isnan(gradient[k])) for k in keys]))
                    names = ["/".join(k) for k, has_nan in zip(keys, nan_fields) if has_nan]
                    print(f"  process input gradients containing NaN: {names}", flush=True)
                keep = np.asarray(jnp.stack([jnp.any(gradient[key] != 0) for key in keys]))
                for key, live in zip(keys, keep):
                    if live:
                        adjoint[key] = gradient[key] + adjoint[key] if key in adjoint else gradient[key]
            del backward, gradient, inputs, _
        return adjoint

    def baseline_gradient(self, directory):
        # Save only evolving fields every ten hours. To apply each single-step
        # transpose, replay its prefix from the nearest lossless checkpoint.
        with TemporaryDirectory(dir=directory, prefix="trajectory-") as tmp:
            state = self.initial(self.zeros)
            for index in range(self.steps):
                if index % 10 == 0:
                    changes = self.changed(state)
                    np.savez(Path(tmp) / f"{index}.npz", **{
                        group + "/" + name: np.asarray(value) for (group, name), value in changes.items()})
                    del changes
                    print(f"Baseline forward {index + 1}/{self.steps}", flush=True)
                state = self.step(state, index)
                if bool(failed(state["ice_step_mod"])):
                    raise ValueError(f"Baseline physics failure at step {index + 1}")
            value, seed = jax.value_and_grad(self.objective)(state["ice_state"]["vicen"])
            value = float(value)
            if not np.isfinite(value):
                raise ValueError("Nonfinite baseline objective")
            print(f"Baseline forward completed: J={value:.16g} m", flush=True)
            adjoint = {("ice_state", "vicen"): seed}
            del state
            for index in reversed(range(self.steps)):
                start = index - index % 10
                with np.load(Path(tmp) / f"{start}.npz") as checkpoint:
                    state = replace_fields(self.state, {
                        tuple(key.split("/")): jax.device_put(checkpoint[key]) for key in checkpoint.files})
                for replay in range(start, index):
                    state = self.step(state, replay)
                adjoint = self.reverse_step(state, index, adjoint)
                del state
                if not adjoint:
                    return value, jax.device_get(self.zeros)
                if index % 10 == 0:
                    print(f"Baseline reverse reached hour {index}", flush=True)

            def initial_fields(delta):
                out = self.initial(delta)
                return {key: out[key[0]][key[1]] for key in adjoint}
            _, backward = jax.vjp(initial_fields, self.zeros)
            return value, jax.device_get(backward(adjoint)[0])
