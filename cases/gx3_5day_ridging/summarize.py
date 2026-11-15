"""Summarize ordinary paired runs separately from stage diagnostics."""
import csv
import json
from pathlib import Path
import statistics

directory = Path(__file__).resolve().parent
results = json.loads((directory / "results.json").read_text())
ordinary = [r for r in results["runs"] if r["label"].startswith("warm")]
summary = {"baseline_head": "629eaa4", "ordinary_runs": len(ordinary)}
for mode in ("baseline", "candidate"):
    rows = [r for r in ordinary if r["mode"] == mode]
    summary[mode] = dict(
        labels=[r["label"] for r in rows],
        mean_step_ms=statistics.mean(r["stable_mean_ms"] for r in rows),
        gpu_mean_percent=statistics.mean(r["gpu"]["mean"] for r in rows),
        **{key: statistics.mean(float(r["total"][key]) for r in rows)
           for key in ("compile_seconds", "run_seconds", "output_seconds", "wall_seconds")})
assert summary["baseline"]["labels"] == summary["candidate"]["labels"], "Incomplete ordinary pairs"
summary["loop_reduction_percent"] = 100 * (1 - summary["candidate"]["mean_step_ms"] / summary["baseline"]["mean_step_ms"])
summary["run_reduction_percent"] = 100 * (1 - summary["candidate"]["run_seconds"] / summary["baseline"]["run_seconds"])
summary["pairs"] = []
for label in sorted({r["label"] for r in ordinary}):
    pair = {r["mode"]: r for r in ordinary if r["label"] == label}
    if len(pair) == 2:
        summary["pairs"].append(dict(label=label, baseline_ms=pair["baseline"]["stable_mean_ms"],
                                     candidate_ms=pair["candidate"]["stable_mean_ms"],
                                     reduction_percent=100*(1-pair["candidate"]["stable_mean_ms"]/pair["baseline"]["stable_mean_ms"])))
summary["all_netcdf_comparisons_equal"] = all(not r["differences"] for r in results["comparisons"])
summary["all_output_sha256_equal"] = len({tuple(sorted(r["output_sha256"].items())) for r in results["runs"]}) == 1
detail = []
for run in results["runs"]:
    if run["label"] == "detailed":
        for stage in run["stages"]:
            detail.append(dict(mode=run["mode"], stage=stage["stage"],
                               compile_seconds=stage["compile_seconds"],
                               run_seconds=stage["execution_seconds"],
                               output_seconds=stage["output_seconds"],
                               stable_mean_ms=float(stage["stable_11_119_execution_mean"])*1000
                               if stage["stable_11_119_execution_mean"] else ""))
if detail:
    with (directory / "stage_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
(directory / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
