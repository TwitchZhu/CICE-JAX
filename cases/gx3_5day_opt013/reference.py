"""Original horizontal driver for full-model comparisons."""
from pathlib import Path
from cicecore.cicedyn.general import ice_step_mod


def load_baseline():
    source = Path("cases/gx3_5day_opt013/baseline_horizontal.txt").read_text()
    namespace = dict(ice_step_mod.__dict__)
    exec(compile(source,"baseline_horizontal.txt","exec"),namespace)
    return namespace["step_dyn_horiz"]
