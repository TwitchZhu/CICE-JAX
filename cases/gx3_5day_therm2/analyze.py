"""Export each trial's timing and compare all saved NetCDF fields."""
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import netCDF4
import numpy as np

experiment = Path(__file__).resolve().parent
root = experiment.parent.parent
runs = []
timers = []
for mode in ("baseline", "candidate"):
    case = experiment / mode
    for metadata in sorted(case.glob("*.json")):
        if metadata.name == "case.json":
            continue
        record = json.loads(metadata.read_text())
        label = record["label"]
        log = case / record["log"]
        output = case / "timing" / label
        subprocess.run([sys.executable, str(root / "configuration/scripts/summarize_timing.py"),
                        str(log), "--gpu-samples", str(case / (label + "_gpu.csv")),
                        "--output", str(output)], check=True)
        text = log.read_text()
        scopes = {int(number): dict(re.findall(r"(\w+)=([^ ]+)", values.split(" note=")[0]),
                                    note=values.split(" note=")[-1])
                  for number, values in re.findall(r"TIMER_SCOPE id=(\d+) (.*)", text)}
        for number, name, run, compile_time, total_time in re.findall(
                r"^Timer\s+(\d+):\s+(.*?)\s+run=\s*(\S+) s\s+compile=\s*(\S+) s\s+total=\s*(\S+) s", text, re.M):
            scope = scopes[int(number)]
            timers.append(dict(mode=mode, label=label, timer_id=int(number), name=name,
                               run_seconds=run, compile_seconds=compile_time, total_seconds=total_time,
                               measured=scope["measured"], disabled=scope["disabled"],
                               stage_steps=scope["stage_steps"], note=scope["note"]))
        total = re.search(r"^TIMING_TOTAL completed=.*$", text, re.M)[0]
        record["total"] = dict(re.findall(r"(\w+)=([^ ]+)", total))
        assert record["total"]["completed"] == "true", log
        with (output / "steps.csv").open() as stream:
            steps = list(csv.DictReader(stream))
        assert [int(row["step"]) for row in steps] == list(range(1, 121)), log
        stable = [row for row in steps if 11 <= int(row["step"]) <= 119]
        record["stable_mean_ms"] = statistics.mean(float(row["execution_seconds"]) for row in stable) * 1000
        record["stable_median_ms"] = statistics.median(float(row["execution_seconds"]) for row in stable) * 1000
        left = float(stable[0]["start_monotonic"]) + 1
        right = float(stable[-1]["end_monotonic"]) - 1
        with (case / (label + "_gpu.csv")).open() as stream:
            gpu = [float(row["utilization.gpu [%]"]) for row in csv.DictReader(stream, skipinitialspace=True)
                   if left <= float(row["sample_monotonic"]) < right]
        record["gpu"] = dict(samples=len(gpu), mean=statistics.mean(gpu),
                             median=statistics.median(gpu), maximum=max(gpu))
        with (output / "stage_summary.csv").open() as stream:
            record["stages"] = list(csv.DictReader(stream))
        runs.append(record)

comparisons = []
target = experiment / "candidate"
if not list(target.rglob("*.nc")):
    target = experiment / "baseline"
for reference in (experiment / "baseline", experiment.parent / "gx3_5day_optimization/final"):
    for left in sorted(reference.rglob("*.nc")):
        relative = left.relative_to(reference)
        right = target / relative
        if not right.exists():
            raise FileNotFoundError(right)
        record = dict(reference=str(reference.relative_to(root)), file=str(relative), variables=0, differences=[])
        with netCDF4.Dataset(left) as a, netCDF4.Dataset(right) as b:
            assert set(a.variables) == set(b.variables)
            assert set(a.dimensions) == set(b.dimensions)
            for name, dimension in a.dimensions.items():
                assert len(dimension) == len(b.dimensions[name])
                assert dimension.isunlimited() == b.dimensions[name].isunlimited()
            assert set(a.ncattrs()) == set(b.ncattrs())
            for name in a.ncattrs():
                np.testing.assert_equal(a.getncattr(name), b.getncattr(name))
            for name, av in a.variables.items():
                bv = b.variables[name]
                assert av.dtype == bv.dtype and av.dimensions == bv.dimensions
                assert set(av.ncattrs()) == set(bv.ncattrs())
                for attr in av.ncattrs():
                    np.testing.assert_equal(av.getncattr(attr), bv.getncattr(attr))
                x, y = av[:], bv[:]
                np.testing.assert_array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y))
                x, y = np.ma.compressed(x), np.ma.compressed(y)
                record["variables"] += 1
                if np.issubdtype(x.dtype, np.number):
                    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)), name
                if not np.array_equal(x, y):
                    record["differences"].append(dict(variable=name, count=int(np.count_nonzero(x != y)),
                                                       max_abs=float(np.max(np.abs(x - y)))))
        comparisons.append(record)
result = dict(runs=runs, comparisons=comparisons)
(experiment / "results.json").write_text(json.dumps(result, indent=2))
with (experiment / "timers.csv").open("w", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=list(timers[0]))
    writer.writeheader()
    writer.writerows(timers)
with (experiment / "runs.csv").open("w", newline="") as output:
    rows = [dict(mode=run["mode"], label=run["label"], **run["total"],
                 stable_mean_ms=run["stable_mean_ms"], stable_median_ms=run["stable_median_ms"],
                 gpu_mean_percent=run["gpu"]["mean"], gpu_samples=run["gpu"]["samples"])
            for run in runs]
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for record in runs:
    print(record["mode"], record["label"], record["total"],
          "stable_ms", record["stable_mean_ms"], "GPU", record["gpu"])
for record in comparisons:
    print("COMPARISON", record)
