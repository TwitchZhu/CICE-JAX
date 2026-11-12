"""Measure therm2 substages on the saved step-20 input; not a throughput test."""
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time
import zipfile

experiment = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment.parent.parent))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(experiment.parent / "gx3_5day_optimization/.jax_cache")
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general.ice_step_mod import _therm2_columns_compiled
from icepack.columnphysics.icepack_therm_itd import icepack_step_therm2

jax.config.update("jax_enable_x64", True)
if (experiment / "therm2_input.pkl").exists():
    with (experiment / "therm2_input.pkl").open("rb") as stream:
        values = list(pickle.load(stream))
else:
    with zipfile.ZipFile(experiment / "archive/therm2_input.zip") as archive:
        with archive.open("therm2_input.pkl") as stream:
            values = list(pickle.load(stream))
fields, dt, hin_max, parameters, config, fsd = values
fields, hin_max, parameters, fsd = jax.tree.map(jnp.asarray, (fields, hin_max, parameters, fsd))
layout, flags, options = (dict(items) for items in config)
compiled = {}
records = {}


def dispatch(name, function, *arrays):
    if name not in compiled:
        compiled[name] = jax.jit(jax.vmap(function))
        records[name] = dict(samples_seconds=[])
    jax.block_until_ready(arrays)
    started = time.perf_counter()
    output = jax.block_until_ready(compiled[name](*arrays))
    elapsed = time.perf_counter() - started
    if "first_call_seconds" not in records[name]:
        records[name]["first_call_seconds"] = elapsed
        print(name, "first", elapsed, flush=True)
    else:
        records[name]["samples_seconds"].append(elapsed)
    return output


for repeat in range(21):
    output = icepack_step_therm2(
        dt, hin_max, fields, layout, flags, options, parameters,
        flags.get("bio_index", ()), *fsd, column_call=dispatch)
    jax.block_until_ready(output)

reference = jax.block_until_ready(_therm2_columns_compiled(fields, dt, hin_max, parameters, config, fsd))
differences = []
for index, (left, right) in enumerate(zip(jax.tree.leaves(reference), jax.tree.leaves(output))):
    left, right = np.asarray(left), np.asarray(right)
    if not np.array_equal(left, right, equal_nan=True):
        differences.append(dict(leaf=index, max_abs=float(np.max(np.abs(left - right)))))
for record in records.values():
    record["median_ms"] = statistics.median(record["samples_seconds"]) * 1000
    record["mean_ms"] = statistics.mean(record["samples_seconds"]) * 1000
report = dict(
    note="Separate compiled substages on one fixed input. First call includes compile/loading/execution; not full-loop throughput.",
    stages=records, differences_from_fused_columns=differences,
    cells=int(fields["aice"].shape[0]),
    with_ice=int(np.count_nonzero(np.asarray(fields["aicen"]).sum(axis=-1) > float(parameters["puny"]))),
    freezing=int(np.count_nonzero(np.asarray(fields["frzmlt"]) > 0)),
    jax=jax.__version__, device=str(jax.devices()[0]))
(experiment / "diagnosis.json").write_text(json.dumps(report, indent=2))
print(json.dumps({name: record["median_ms"] for name, record in records.items()}), flush=True)
print("Separate-stage numerical differences:", differences, flush=True)
