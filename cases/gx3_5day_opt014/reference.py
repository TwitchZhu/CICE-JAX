"""Original remap integral function for full-model comparisons."""
from pathlib import Path
from cicecore.cicedyn.dynamics import ice_transport_remap


def load_baseline():
    source = Path("cases/gx3_5day_opt014/baseline_integrals.txt").read_text()
    namespace = dict(ice_transport_remap.__dict__)
    exec(compile(source,"baseline_integrals.txt","exec"),namespace)
    return namespace["transport_integrals"]
