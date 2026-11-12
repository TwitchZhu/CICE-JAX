"""Run alternating warm five-day comparisons and stage diagnostics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

experiment = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--followup", action="store_true", help="Reverse the order for a third pair.")
args = parser.parse_args()
if not args.followup:
    for script, label in (("profile_feedback.py", "feedback"), ("check_replay.py", "replay")):
        print("START", label, flush=True)
        with (experiment / (label + ".console")).open("w") as output:
            subprocess.run([sys.executable, str(experiment / script)],
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        print("PASS", label, flush=True)
pairs = (("candidate", "warm3"), ("baseline", "warm3")) if args.followup else (
    ("baseline", "warm1"), ("candidate", "warm1"),
    ("candidate", "warm2"), ("baseline", "warm2"),
    ("baseline", "detailed"), ("candidate", "detailed"))
for mode, label in pairs:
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
print("DONE", flush=True)
