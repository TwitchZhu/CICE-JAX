"""Radiation reference retained for the rejected gather experiment."""
from pathlib import Path
from cicecore.cicedyn.general import ice_step_mod


def load_baseline():
    source = Path("cases/gx3_5day_opt013/baseline_radiation.txt").read_text()
    namespace = dict(ice_step_mod.__dict__)
    exec(compile(source, "baseline_radiation.txt", "exec"), namespace)
    return namespace["_step_radiation_compiled"]
