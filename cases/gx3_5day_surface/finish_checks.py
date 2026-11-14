"""Run regressions in independent dtype contexts, then audit experiment evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys

experiment = Path(__file__).resolve().parent
results = json.loads((experiment / "results.json").read_text())
assert len(results["runs"]) >= 6
commands = (
    ("tests", [sys.executable, "-m", "unittest", "test_forcing_cache", "test_forcing_upload",
               "test_case_setup", "test_run_timing", "test_therm1_packing",
               "test_runtime_diags", "test_timing_report"]),
    ("rebin", [sys.executable, "-m", "unittest", "test_therm2_rebin_guard"]),
    ("verification", [sys.executable, str(experiment / "verify_results.py")]),
)
for label, command in commands:
    print("START", label, flush=True)
    with (experiment / (label + ".console")).open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                                PYTHONPATH=".:test"))
    print("PASS", label, flush=True)
