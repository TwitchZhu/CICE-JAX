"""Run post-benchmark diagnostics and regression checks without overlapping timing runs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

experiment = Path(__file__).resolve().parent
results = json.loads((experiment / "results.json").read_text())
assert len(results["runs"]) == 6
if not (experiment / "matrix_check_cpu.json").exists():
    shutil.copy2(experiment / "matrix_check.json", experiment / "matrix_check_cpu.json")
commands = (
    ("picard_distribution", [sys.executable, str(experiment / "picard_distribution.py")]),
    ("matrix_gpu", [sys.executable, str(experiment / "check_matrix.py")]),
    ("tests", [sys.executable, "-m", "unittest", "test_forcing_cache", "test_forcing_upload",
               "test_case_setup", "test_run_timing", "test_therm1_packing",
               "test_runtime_diags", "test_timing_report"]),
    # This float32 fixture must not inherit the other modules' global x64 setting.
    ("rebin", [sys.executable, "-m", "unittest", "test_therm2_rebin_guard"]),
    ("verification", [sys.executable, str(experiment / "verify_results.py")]),
)
for label, command in commands:
    if "--tests-only" in sys.argv and label in ("picard_distribution", "matrix_gpu"):
        continue
    print("START", label, flush=True)
    with (experiment / (label + ".console")).open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                                PYTHONPATH=".:test"))
    print("PASS", label, flush=True)
