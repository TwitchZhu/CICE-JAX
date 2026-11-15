"""Audit the model diff, runtime provenance, timing windows and numerical checks."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess

experiment = Path(__file__).resolve().parent
root = experiment.parents[1]
source_path = "icepack/columnphysics/icepack_mechred.py"
old_bytes = subprocess.check_output(["git", "-C", str(root), "show", "629eaa4:" + source_path])
old_tree, new_tree = ast.parse(old_bytes), ast.parse((root / source_path).read_text())
for tree in (old_tree, new_tree):
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef) or node.name != "ridge_shift"]
assert ast.dump(old_tree) == ast.dump(new_tree), "Changes outside ridge_shift"
results = json.loads((experiment / "results.json").read_text())
reference = json.loads((experiment.parent / "gx3_5day_gpu_diagnosis/capture.json").read_text())["output_sha256"]
for run in results["runs"]:
    assert run["output_sha256"] == reference
    for path, sha in run["provenance"]["source_sha256"].items():
        data = old_bytes if run["label"] == "capture" and path == source_path else (root / path).read_bytes()
        # Git stores LF, whereas the baseline Windows working file may use CRLF.
        if run["label"] == "capture" and path == source_path:
            assert sha in {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()}
        else:
            assert hashlib.sha256(data).hexdigest() == sha, path
    assert run["provenance"]["baseline_overrides"] == ([] if run["mode"] == "candidate" else ["ridge_shift"])
    assert run["provenance"]["solver_baseline_commit"] == "629eaa4"
    with (experiment / run["mode"] / "timing" / run["label"] / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in steps] == list(range(1, 121))
    for row in steps:
        if 11 <= int(row["step"]) <= 119:
            assert float(row["compile_seconds"]) == 0
            assert float(row["output_seconds"]) == 0
assert all(not row["differences"] for row in results["comparisons"])
snapshot = json.loads((experiment / "snapshot_check.json").read_text())
assert len(snapshot["checks"]) == 5 and all(row["equal"] and row["finite"] for row in snapshot["checks"])
assert snapshot["candidate_sha256"] == hashlib.sha256((root / source_path).read_bytes()).hexdigest()
tracers = json.loads((experiment / "tracer_check.json").read_text())
assert len(tracers) == 24 and all(row["finite"] and row["failure_equal"] for row in tracers)
assert "Ran 33 tests" in (experiment / "tests.console").read_text() and "OK" in (experiment / "tests.console").read_text()
assert "Ran 1 test" in (experiment / "rebin.console").read_text() and "OK" in (experiment / "rebin.console").read_text()
result = dict(completed_runs=len(results["runs"]), steps_each=120, output_files_each=len(reference),
              variables_each=sum(row["variables"] for row in results["comparisons"]
                                 if row["reference"] == str((experiment / "baseline").relative_to(root))),
              output_sha256_equal=True, netcdf_variables_equal=True, source_hashes_match=True,
              baseline_overrides_verified=True, only_ridge_shift_changed=True,
              stable_window_compile_and_output_zero=True, snapshot_checks=5,
              tracer_scenarios=24, regression_tests_passed=34,
              jinsi_verified=False, gx1_verified=False, ninety_days_verified=False,
              full_model_gradients_verified=False)
(experiment / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
