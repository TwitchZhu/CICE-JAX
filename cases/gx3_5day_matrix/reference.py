"""Load the pre-experiment matrix functions from the recorded Git baseline."""
from pathlib import Path
import subprocess
import types

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "09f255c"
SOURCE = "icepack/columnphysics/icepack_therm_mushy.py"
NAMES = ("matrix_elements_nosnow_melt", "matrix_elements_nosnow_cold",
         "matrix_elements_snow_melt", "matrix_elements_snow_cold")


def load_baseline():
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASELINE}:{SOURCE}"], text=True)
    module = types.ModuleType("matrix_baseline")
    exec(compile(source, f"{BASELINE}/{SOURCE}", "exec"), module.__dict__)
    return {name: getattr(module, name) for name in NAMES}
