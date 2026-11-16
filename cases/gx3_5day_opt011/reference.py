"""Restore only the original therm1 batching function for paired experiments."""
from pathlib import Path
from icepack.columnphysics import icepack_therm_vertical as vertical


def load_baseline():
    source = Path("cases/gx3_5day_opt011/baseline_batch.txt").read_text()
    namespace = dict(vertical.__dict__)
    exec(compile(source, "baseline_batch.txt", "exec"), namespace)
    return namespace["_icepack_step_therm1_batch"]


def baseline_halo(array, config, iglob):
    from cicecore.cicedyn.infrastructure.comm.serial.ice_boundary import ice_halo_update_center_jax
    return ice_halo_update_center_jax(array, {name:dict(values) for name,values in config}, iglob)
