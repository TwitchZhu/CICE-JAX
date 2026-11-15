"""Load the original ridging tracers from the recorded Git baseline."""
from pathlib import Path
import subprocess
import types

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "629eaa4"
SOURCE = "icepack/columnphysics/icepack_mechred.py"
NAMES = ("ridge_shift",)


def load_baseline():
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASELINE}:{SOURCE}"], text=True)
    module = types.ModuleType("ridging_baseline")
    exec(compile(source, f"{BASELINE}/{SOURCE}", "exec"), module.__dict__)
    return {name: getattr(module, name) for name in NAMES}
