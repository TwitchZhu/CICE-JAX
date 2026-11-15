"""Load the original layer update solvers from the recorded Git baseline."""
from pathlib import Path
import subprocess
import types

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "4454fee"
SOURCE = "icepack/columnphysics/icepack_therm_mushy.py"
NAMES = ("picard_updates", "picard_updates_enthalpy", "picard_final", "prep_picard")


def load_baseline():
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASELINE}:{SOURCE}"], text=True)
    module = types.ModuleType("layers_baseline")
    exec(compile(source, f"{BASELINE}/{SOURCE}", "exec"), module.__dict__)
    return {name: getattr(module, name) for name in NAMES}
