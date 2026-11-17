"""Check the ordinary runs against each other and the accepted prior round."""
import json
from pathlib import Path

experiment=Path("cases/gx3_5day_opt014")
results=json.loads((experiment/"run_summary.json").read_text())
assert len(results) in (4,6)
metadata=[json.loads((experiment/row["label"]/"metadata.json").read_text()) for row in results]
previous=json.loads(Path("cases/gx3_5day_opt013/dyn_candidate3/metadata.json").read_text())
for row,record in zip(results,metadata):
    for key in ("source_sha256","experiment_sha256","namelist_sha256","head","jax","jaxlib"):
        assert record[key]==metadata[0][key],(row["label"],key)
    assert record["output_sha256"]==previous["output_sha256"],row["label"]
    assert row["equal_variables"]==241 and row["same_file_hashes"]
    window=row["windows"]["31-60"]
    assert window["n"]==30 and window["compile_seconds"]==0 and window["output_seconds"]==0
pairs=[]
pair_indices=[(0,1),(3,2)] + ([(4,5)] if len(results)==6 else [])
for i,j in pair_indices:
    baseline,candidate=results[i],results[j]
    left,right=(row["windows"]["31-60"] for row in (baseline,candidate))
    pairs.append(dict(baseline=baseline["label"],candidate=candidate["label"],
        baseline_ms=left["mean_ms"],candidate_ms=right["mean_ms"],
        reduction_percent=100*(1-right["mean_ms"]/left["mean_ms"]),
        physics_baseline_ms=left["stages_ms"]["physics"],physics_candidate_ms=right["stages_ms"]["physics"],
        forcing_baseline_ms=left["stages_ms"]["forcing"],forcing_candidate_ms=right["stages_ms"]["forcing"],
        gpu_baseline=left["gpu"]["mean_percent"],gpu_candidate=right["gpu"]["mean_percent"]))
verification=dict(identical_source_and_configuration=True,steps=[31,60],
    all_outputs_match_previous_round=True,equal_variables_per_run=241,pairs=pairs,
    concurrent_workload=json.loads((experiment/"environment_note.json").read_text()),
    performance_interpretation="Observed fixed-window differences under concurrent load; not a clean-baseline speedup claim.")
(experiment/"verification.json").write_text(json.dumps(verification,indent=2))
print(json.dumps(verification,indent=2))
