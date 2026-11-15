"""Audit saved timing windows, source provenance and numerical results."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess

experiment = Path(__file__).resolve().parent
root = experiment.parents[1]
source_path = "icepack/columnphysics/icepack_therm_mushy.py"
old_source = subprocess.check_output(["git", "-C", str(root), "show", "4454fee:" + source_path], text=True)
old_tree, new_tree = ast.parse(old_source), ast.parse((root / source_path).read_text())
for tree in (old_tree, new_tree):
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)
                 or node.name not in ("picard_updates", "picard_updates_enthalpy", "picard_final", "prep_picard")]
assert ast.dump(old_tree) == ast.dump(new_tree), "Unexpected physics changes outside the four layer update functions"
results = json.loads((experiment / "results.json").read_text())
reference = json.loads((experiment.parent / "gx3_5day_gpu_diagnosis/capture.json").read_text())["output_sha256"]
for run in results["runs"]:
    assert run["output_sha256"] == reference
    for path, sha in run["provenance"]["source_sha256"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == sha, path
    expected_overrides = [] if run["mode"] == "candidate" else [
        "picard_updates", "picard_updates_enthalpy", "picard_final", "prep_picard"]
    assert run["provenance"]["baseline_overrides"] == expected_overrides
    assert run["provenance"]["solver_baseline_commit"] == "4454fee"
    with (experiment / run["mode"] / "timing" / run["label"] / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in steps] == list(range(1, 121))
    for row in steps:
        if 11 <= int(row["step"]) <= 119:
            assert float(row["compile_seconds"]) == 0
            assert float(row["output_seconds"]) == 0
assert all(not item["differences"] for item in results["comparisons"])
snapshots = [json.loads((experiment / name).read_text()) for name in ("snapshot_check.json", "snapshot_repeat.json")]
assert all(row["fields"] == 134 and not row["differences"] for row in snapshots)
replay = json.loads((experiment / "replay_check.json").read_text())
assert len(replay) == 5 and all(row["equal"] and row["finite"] for row in replay)
result = dict(completed_runs=len(results["runs"]), steps_each=120,
              output_files_each=len(reference), variables_each=sum(
                  row["variables"] for row in results["comparisons"]
                  if row["reference"] == str((experiment / "baseline").relative_to(root))),
              source_hashes_match=True, baseline_overrides_verified=True,
              only_layer_updates_changed=True,
              output_sha256_equal=True, netcdf_variables_equal=True,
              stable_window_compile_and_output_zero=True, snapshot_comparisons=2,
              snapshot_fields=134, replay_scenarios=5,
              jinsi_verified=False, gx1_verified=False, ninety_days_verified=False,
              full_model_gradients_verified=False)
assert "Ran 33 tests" in (experiment / "tests.console").read_text()
assert "OK" in (experiment / "tests.console").read_text()
assert "Ran 1 test" in (experiment / "rebin.console").read_text()
assert "OK" in (experiment / "rebin.console").read_text()
result["regression_tests_passed"] = 34
result["rebin_test_isolated_from_global_x64"] = True
columns = json.loads((experiment / "column_check.json").read_text())
assert len(columns) == 8 and all(row["columns"] == 8 for row in columns)
assert all(all(row["converged"]) for row in columns)
assert all(all(field["exactly_equal"] for field in row["differences"][-2:]) for row in columns)
result["column_scenarios"] = 64
result["column_iteration_counts_and_flags_equal"] = True
layers = json.loads((experiment / "layer_check.json").read_text())
assert len(layers) == 12 and all(row["values"]["finite"] and row["jvp"]["finite"] for row in layers)
result["layer_scenarios"] = 12
result["layer_directional_derivatives_checked"] = True
result["layer_values_exact"] = all(row["values"]["exact"] for row in layers)
result["layer_jvp_exact"] = all(row["jvp"]["exact"] for row in layers)
(experiment / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
