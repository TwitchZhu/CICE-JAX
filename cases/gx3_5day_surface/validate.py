"""Prime the new full-model executable, run two pairs, then stage diagnostics."""
import json
from pathlib import Path
import subprocess
import sys

experiment = Path(__file__).resolve().parent
for mode, label in (("candidate", "prime"),
                    ("baseline", "warm1"), ("candidate", "warm1"),
                    ("candidate", "warm2"), ("baseline", "warm2"),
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
    results = json.loads((experiment / "results.json").read_text())
    assert all(not item["differences"] for item in results["comparisons"])
    latest = next(r for r in results["runs"] if r["mode"] == mode and r["label"] == label)
    print("PASS", mode, label, latest["stable_mean_ms"], latest["total"], flush=True)
subprocess.run([sys.executable, str(experiment / "summarize.py")], check=True)
