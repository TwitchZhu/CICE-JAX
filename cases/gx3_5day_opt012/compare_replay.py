"""Compare every saved replay output from independent therm1 processes."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline")
parser.add_argument("candidate")
args = parser.parse_args()
experiment = Path("cases/gx3_5day_opt012")
left = experiment/args.baseline
right = experiment/args.candidate
results = []
for record in json.loads((left/"result.json").read_text())["cases"]:
    name = record["scenario"]
    with np.load(left/(name+".npz")) as baseline, np.load(right/(name+".npz")) as candidate:
        assert baseline.files==candidate.files
        for field in baseline.files:
            assert baseline[field].dtype==candidate[field].dtype
            np.testing.assert_array_equal(baseline[field],candidate[field],err_msg=name+":"+field)
            assert np.all(np.isfinite(candidate[field]))
        results.append(dict(scenario=name,arrays=len(baseline.files),exact=True))
(right/"comparison.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
