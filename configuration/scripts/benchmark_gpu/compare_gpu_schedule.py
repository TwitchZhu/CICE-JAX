"""Compare the gx1 scheduling runs and check the JAX upgrade separately."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from compare_therm1 import compare_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("previous_case", nargs="?", type=Path,
                        help="Completed OPT-019 gx1 five-day case under JAX 0.6.2")
    args = parser.parse_args()
    rows = {}
    comparisons = {}
    report = {"cases": rows, "numerics": comparisons}
    for label in ("baseline", "async_evp", "batch8192"):
        profile, = (args.suite / label / "profiles").glob("cice.runlog.*")
        window = json.loads((profile / "timing/window_summary.json").read_text())
        environment = json.loads((profile / "environment.json").read_text())
        with (profile / "gpu.csv").open() as stream:
            samples = csv.DictReader(stream, skipinitialspace=True)
            memory_key = next(k for k in samples.fieldnames if k.startswith("memory.used"))
            memory = [float(r[memory_key]) for r in samples if r[memory_key].strip().isdigit()]
        rows[label] = {
            "window": window, "environment": environment,
            "device_used_mib_sampled_max_entire_run": max(memory, default=None),
        }
        baseline_ms = rows["baseline"]["window"]["wall_mean_ms"]
        rows[label]["wall_change_percent_vs_baseline"] = 100 * (window["wall_mean_ms"] / baseline_ms - 1)
        print(f"{label}: {window['wall_mean_ms']:.3f} ms/step, "
              f"GPU {window['gpu']['mean_percent']}%, "
              f"wall change {rows[label]['wall_change_percent_vs_baseline']:+.2f}%")

    checks = [(label, label, args.suite / "baseline") for label in rows]
    reference_hashes = {}
    if args.previous_case:
        checks.append(("jax_upgrade", "baseline", args.previous_case))
    for name, label, reference in checks:
        try:
            result = compare_cases(args.suite, [label], reference_case=reference)[label]
        except (ValueError, OSError) as error:
            comparisons[name] = {"status": "failed", "reference": str(reference), "error": str(error)}
        else:
            if reference == args.suite / label:
                reference_hashes[reference] = result["output_sha256"]
            elif reference not in reference_hashes:
                hashes = {}
                for path in result["output_sha256"]:
                    with (reference / path).open("rb") as stream:
                        hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
                reference_hashes[reference] = hashes
            comparisons[name] = {"status": "exact", "reference": str(reference),
                                 "exact_fields": result["exact_fields"],
                                 "output_sha256": result["output_sha256"],
                                 "sha256_matches_reference": reference_hashes[reference] == result["output_sha256"]}
        print(name, comparisons[name]["status"], comparisons[name].get("error", ""))
    if not args.previous_case:
        comparisons["jax_upgrade"] = {"status": "reference_not_supplied"}
    output = args.suite / "comparison.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(output)
    return int(any(result["status"] == "failed" for result in comparisons.values()))


if __name__ == "__main__":
    raise SystemExit(main())
