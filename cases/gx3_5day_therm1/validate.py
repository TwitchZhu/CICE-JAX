"""Run alternating warm five-day comparisons, diagnostics, and a snapshot check."""
import json
from pathlib import Path
import subprocess
import sys

experiment = Path(__file__).resolve().parent
for mode, label in (("baseline", "warm1"), ("candidate", "warm1"),
                    ("baseline", "warm2"), ("candidate", "warm2"),
                    ("baseline", "detailed"), ("candidate", "detailed")):
    print("START", mode, label, flush=True)
    command = [sys.executable, str(experiment / "benchmark.py"), mode, label]
    if label == "detailed":
        command.append("--detailed-timing")
    with (experiment / f"{mode}_{label}.console").open("w") as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
    with (experiment / "analysis.console").open("w") as output:
        subprocess.run([sys.executable, str(experiment / "analyze.py")],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    result = json.loads((experiment / "results.json").read_text())
    assert all(not item["differences"] for item in result["comparisons"])
    print("PASS", mode, label, "all NetCDF variables match", flush=True)
print("START snapshot check", flush=True)
with (experiment / "snapshot.console").open("w") as output:
    subprocess.run([sys.executable, str(experiment / "check_snapshot.py")],
                   stdout=output, stderr=subprocess.STDOUT, check=True)
print("DONE", flush=True)
