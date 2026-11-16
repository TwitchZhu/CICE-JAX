"""Restore only the original therm1 batching function for paired experiments."""
from pathlib import Path
from icepack.columnphysics import icepack_therm_vertical as vertical


def load_baseline():
    source = Path("cases/gx3_5day_opt010/baseline_batch.txt").read_text()
    namespace = dict(vertical.__dict__)
    exec(compile(source, "baseline_batch.txt", "exec"), namespace)
    return namespace["_icepack_step_therm1_batch"]


def load_reset_baseline():
    from types import FunctionType
    from cicecore.cicedyn.general import ice_flux
    source = Path("cases/gx3_5day_opt010/baseline_reset.txt").read_text()
    namespace = dict(ice_flux.__dict__)
    exec(compile(source, "baseline_reset.txt", "exec"), namespace)
    function = namespace["init_history_dyn"]
    # Initialization allocates module arrays after this reference is loaded.
    return FunctionType(function.__code__, ice_flux.__dict__, function.__name__,
                        function.__defaults__, function.__closure__)
