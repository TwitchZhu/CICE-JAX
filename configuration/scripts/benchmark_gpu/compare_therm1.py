"""Compare the NetCDF outputs and steady timings of five-day therm1 runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from netCDF4 import Dataset
import numpy as np


def compare_cases(experiment, labels, reference_case=None):
    if reference_case is None:
        reference_case = experiment / labels[0]
    reference_files = sorted(p.relative_to(reference_case) for p in reference_case.rglob("*.nc"))
    if len(reference_files) != 3:
        raise ValueError(f"{reference_case}: expected three NetCDF outputs, found {reference_files}")

    rows = {}
    for label in labels:
        case = experiment / label
        if sorted(p.relative_to(case) for p in case.rglob("*.nc")) != reference_files:
            raise ValueError(f"{label}: output file set differs")
        count = 0
        hashes = {}
        for rel in reference_files:
            with Dataset(case / rel) as actual, Dataset(reference_case / rel) as reference:
                if actual.variables.keys() != reference.variables.keys():
                    raise ValueError(f"{label}/{rel}: variable names differ")
                for key, variable in actual.variables.items():
                    expected = reference[key]
                    x, y = variable[:], expected[:]
                    field = f"{label}/{rel}/{key}"
                    if variable.dtype != expected.dtype or variable.dimensions != expected.dimensions or x.shape != y.shape:
                        raise ValueError(f"{field}: dtype, dimensions or shape differ")
                    if not np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y)):
                        raise ValueError(f"{field}: missing-data masks differ")
                    if not np.all(np.isfinite(np.ma.compressed(x))):
                        raise ValueError(f"{field}: non-finite values")
                    actual_data, expected_data = np.ma.getdata(x), np.ma.getdata(y)
                    if not np.array_equal(actual_data, expected_data):
                        index = np.unravel_index(np.argmax(actual_data != expected_data), x.shape)
                        raise ValueError(f"{field}{index}: actual={actual_data[index]}, reference={expected_data[index]}")
                    count += 1
            digest = hashlib.sha256()
            with (case / rel).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[rel.as_posix()] = digest.hexdigest()

        window_file, = case.glob("profiles/*/timing/window_summary.json")
        window = json.loads(window_file.read_text())
        with window_file.with_name("steps.csv").open() as stream:
            if [int(row["step"]) for row in csv.DictReader(stream)] != list(range(1, 121)):
                raise ValueError(f"{label}: expected steps 1-120")
        if (window["first_step"], window["last_step"], window["steps"]) != (31, 60, 30):
            raise ValueError(f"{label}: expected timing window 31-60")
        if not window["gpu"]["samples"]:
            raise ValueError(f"{label}: empty GPU sampling window")
        rows[label] = dict(exact_fields=count, output_sha256=hashes, window=window)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--repeat", action="store_true",
                        help="Compare baseline1, candidate1, candidate2, baseline2.")
    args = parser.parse_args()
    labels = (("baseline1", "candidate1", "candidate2", "baseline2") if args.repeat
              else ("baseline1", "candidate1"))
    rows = compare_cases(args.suite, labels)
    baselines = [row["window"] for name, row in rows.items() if name.startswith("baseline")]
    candidates = [row["window"] for name, row in rows.items() if name.startswith("candidate")]
    baseline_wall = sum(row["wall_mean_ms"] for row in baselines) / len(baselines)
    candidate_wall = sum(row["wall_mean_ms"] for row in candidates) / len(candidates)
    baseline_gpu = sum(row["gpu"]["mean_percent"] for row in baselines) / len(baselines)
    candidate_gpu = sum(row["gpu"]["mean_percent"] for row in candidates) / len(candidates)
    changes = dict(
        wall_time_change_percent=100 * (candidate_wall / baseline_wall - 1),
        gpu_change_percentage_points=candidate_gpu - baseline_gpu)
    report = {"cases": rows, "candidate_vs_baseline": changes}
    if args.repeat:
        report["pairs"] = []
        for base_name, candidate_name in (("baseline1", "candidate1"), ("baseline2", "candidate2")):
            base, candidate = rows[base_name]["window"], rows[candidate_name]["window"]
            report["pairs"].append(dict(
                baseline=base_name, candidate=candidate_name,
                wall_time_change_percent=100 * (candidate["wall_mean_ms"] / base["wall_mean_ms"] - 1),
                physics_ms_change=(candidate["stages"]["physics"]["execution_ms_per_window_step"]
                                   - base["stages"]["physics"]["execution_ms_per_window_step"]),
                forcing_ms_change=(candidate["stages"]["forcing"]["execution_ms_per_window_step"]
                                   - base["stages"]["forcing"]["execution_ms_per_window_step"])))
        report["repeat_summary"] = dict(
            run_order=list(labels), baseline_wall_mean_ms=baseline_wall,
            candidate_wall_mean_ms=candidate_wall,
            baseline_gpu_mean_percent=baseline_gpu, candidate_gpu_mean_percent=candidate_gpu,
            averaging="Equal weight per run; each timing window contains 30 steps.")
    path = args.suite / "comparison.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
    for label, row in rows.items():
        w = row["window"]
        print(f"{label}: {w['wall_mean_ms']:.3f} ms/step, "
              f"physics {w['stages']['physics']['execution_ms_per_window_step']:.3f} ms/step, "
              f"GPU {w['gpu']['mean_percent']:.2f}%, {row['exact_fields']} exact variables")
    if args.repeat:
        for pair in report["pairs"]:
            print(f"{pair['candidate']} vs {pair['baseline']}: "
                  f"wall {pair['wall_time_change_percent']:+.3f}%, "
                  f"physics {pair['physics_ms_change']:+.3f} ms/step, "
                  f"forcing {pair['forcing_ms_change']:+.3f} ms/step")
        print(f"Repeat mean wall change: {changes['wall_time_change_percent']:+.3f}%")
    print(path)
