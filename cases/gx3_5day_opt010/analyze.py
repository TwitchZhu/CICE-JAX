"""Summarize comparable ordinary runs and compare every NetCDF variable."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics

import netCDF4
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("labels", nargs="+")
args = parser.parse_args()
experiment = Path("cases/gx3_5day_opt010")
results = []
reference = experiment / args.labels[0]
for label in args.labels:
    case = experiment / label
    metadata = json.loads((case / "metadata.json").read_text())
    text = (case / metadata["log"]).read_text()
    steps = list(csv.DictReader((case / "timing/steps.csv").open()))
    assert [int(r["step"]) for r in steps] == list(range(1, 121))
    stages = list(csv.DictReader((case / "timing/stages.csv").open()))
    samples = list(csv.DictReader((case / "gpu.csv").open(), skipinitialspace=True))
    total = re.search(r"^TIMING_TOTAL completed=.*$", text, re.M)[0]
    row = dict(label=label, options=metadata["options"], total=total,
               output=re.search(r"^TIMING_OUTPUT history_seconds=.*$", text, re.M)[0], windows={})
    for first, last in ((11, 119), (31, 49), (51, 119), (31, 119)):
        selected = [r for r in steps if first <= int(r["step"]) <= last]
        values = [float(r["logged_wall_seconds"]) for r in selected]
        window = dict(n=len(values), mean_ms=statistics.mean(values)*1000,
                      median_ms=statistics.median(values)*1000, p95_ms=float(np.percentile(values,95))*1000,
                      compile_seconds=sum(float(r["compile_seconds"]) for r in selected),
                      output_seconds=sum(float(r["output_seconds"]) for r in selected))
        intervals = [(float(r["start_monotonic"]), float(r["end_monotonic"])) for r in stages
                     if first <= int(r["step"]) <= last and "." not in r["stage"]]
        left = min(a for a,b in intervals)
        right = max(b for a,b in intervals)
        gpu = [s for s in samples if left + 1 <= float(s["sample_monotonic"]) <= right - 1]
        window["gpu"] = dict(samples=len(gpu), mean_percent=statistics.mean(float(s["utilization.gpu [%]"]) for s in gpu),
                             mean_power_w=statistics.mean(float(s["power.draw [W]"]) for s in gpu),
                             min_sm_mhz=min(float(s["clocks.current.sm [MHz]"]) for s in gpu),
                             max_sm_mhz=max(float(s["clocks.current.sm [MHz]"]) for s in gpu)) if gpu else None
        window["stages_ms"] = {name: sum(float(r["execution_seconds"]) for r in stages
                                         if r["stage"]==name and first<=int(r["step"])<=last)*1000/len(selected)
                               for name in sorted({r["stage"] for r in stages
                                                   if first<=int(r["step"])<=last})}
        row["windows"][f"{first}-{last}"] = window
    variables = 0
    for rel in metadata["output_sha256"]:
        with netCDF4.Dataset(reference / rel) as left, netCDF4.Dataset(case / rel) as right:
            assert left.variables.keys() == right.variables.keys()
            assert {k:len(v) for k,v in left.dimensions.items()} == {k:len(v) for k,v in right.dimensions.items()}
            for name, variable in left.variables.items():
                other = right.variables[name]
                assert variable.dimensions == other.dimensions and variable.dtype == other.dtype
                x, y = variable[:], other[:]
                np.testing.assert_array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y))
                np.testing.assert_array_equal(np.ma.getdata(x), np.ma.getdata(y), err_msg=f"{label}:{rel}:{name}")
                assert np.all(np.isfinite(np.ma.compressed(y))), name
                variables += 1
    row["equal_variables"] = variables
    row["same_file_hashes"] = metadata["output_sha256"] == json.loads((reference/"metadata.json").read_text())["output_sha256"]
    results.append(row)
    print(label, "31-119 ms",row["windows"]["31-119"]["mean_ms"], "GPU",row["windows"]["31-119"]["gpu"], "equal", variables)
(experiment / "run_summary.json").write_text(json.dumps(results, indent=2))
