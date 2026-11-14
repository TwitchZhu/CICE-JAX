"""Load the original surface-state solvers from the recorded Git baseline."""
from pathlib import Path
import subprocess
import types

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "1185003"
SOURCE = "icepack/columnphysics/icepack_therm_mushy.py"
NAMES = ("two_stage_solver_snow", "two_stage_solver_nosnow")


def load_baseline():
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASELINE}:{SOURCE}"], text=True)
    module = types.ModuleType("matrix_baseline")
    exec(compile(source, f"{BASELINE}/{SOURCE}", "exec"), module.__dict__)
    return {name: getattr(module, name) for name in NAMES}
