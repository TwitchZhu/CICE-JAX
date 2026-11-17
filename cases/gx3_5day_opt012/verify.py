"""Check the six ordinary runs against each other and the accepted prior round."""
import json
from pathlib import Path

experiment=Path("cases/gx3_5day_opt012")
results=json.loads((experiment/"run_summary.json").read_text())
assert len(results)==6
metadata=[json.loads((experiment/row["label"]/"metadata.json").read_text()) for row in results]
previous=json.loads(Path("cases/gx3_5day_opt011/halo_candidate3/metadata.json").read_text())
for row,record in zip(results,metadata):
    for key in ("source_sha256","experiment_sha256","namelist_sha256","head","jax","jaxlib"):
        assert record[key]==metadata[0][key],(row["label"],key)
    assert record["output_sha256"]==previous["output_sha256"],row["label"]
    assert row["equal_variables"]==241 and row["same_file_hashes"]
    window=row["windows"]["31-60"]
    assert window["n"]==30 and window["compile_seconds"]==0 and window["output_seconds"]==0
pairs=[]
for baseline,candidate in ((results[0],results[1]),(results[3],results[2]),(results[4],results[5])):
    left,right=(row["windows"]["31-60"] for row in (baseline,candidate))
    pairs.append(dict(baseline=baseline["label"],candidate=candidate["label"],
        baseline_ms=left["mean_ms"],candidate_ms=right["mean_ms"],
        reduction_percent=100*(1-right["mean_ms"]/left["mean_ms"]),
        physics_baseline_ms=left["stages_ms"]["physics"],physics_candidate_ms=right["stages_ms"]["physics"],
        forcing_baseline_ms=left["stages_ms"]["forcing"],forcing_candidate_ms=right["stages_ms"]["forcing"],
        gpu_baseline=left["gpu"]["mean_percent"],gpu_candidate=right["gpu"]["mean_percent"]))
verification=dict(identical_source_and_configuration=True,steps=[31,60],
    all_outputs_match_previous_round=True,equal_variables_per_run=241,pairs=pairs)
(experiment/"verification.json").write_text(json.dumps(verification,indent=2))
print(json.dumps(verification,indent=2))
