"""Measure minimal stress arguments with unchanged compiled arithmetic."""
import gzip
import json
import os
from pathlib import Path
import pickle
import re
import statistics
import sys
import time

os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / "cases/archive/optimization/gx3_5day_optimization/.jax_cache")
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
sys.path.insert(0, str(Path.cwd()))
import jax
import jax.numpy as jnp
import numpy as np
from cicecore.cicedyn.general import ice_step_mod

jax.config.update("jax_enable_x64", True)
namelist = Path("cases/gx3_5day_opt012/rad_candidate3/ice_in").read_text()
domain = {name: re.search(r"^\s*" + name + r"\s*=\s*'([^']+)'", namelist, re.M)[1]
          for name in ("ew_boundary_type", "ns_boundary_type")}
result = []
for step in (30, 50):
    with gzip.open(Path("cases/gx3_5day_opt010/baseline_capture") / f"radiation_step{step}.pkl.gz", "rb") as stream:
        values = list(pickle.load(stream))
    tree = jax.tree.map(jnp.asarray, values[0])
    dimensions = dict(values[1])["ice_domain_size"]
    config = (("ice_domain_size", dimensions), ("ice_domain", tuple(sorted(domain.items()))))

    def reduced():
        return {
            "state": {
                "ice_state": {"aiU": tree["state"]["ice_state"]["aiU"]},
                "ice_flux": {name: tree["state"]["ice_flux"][name] for name in (
                    "strocnxU", "strocnyU", "strocnxT_iavg", "strocnyT_iavg")},
            },
            "constants": {
                "ice_grid": {name: tree["constants"]["ice_grid"][name] for name in (
                    "uarea", "uvm", "tarea")},
                "ice_boundary": {"iglob": tree["constants"]["ice_boundary"]["iglob"]},
            },
        }

    functions = {
        "baseline": lambda: ice_step_mod._horizontal_stress_compiled(tree, config),
        "candidate": lambda: ice_step_mod._horizontal_stress_compiled(reduced(), config),
    }
    outputs = []
    for mode, function in functions.items():
        start = time.perf_counter()
        outputs.append(jax.device_get(function()))
        print("PREPARE", step, mode, time.perf_counter() - start, flush=True)
    for left, right in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1])):
        np.testing.assert_array_equal(left, right)
        assert np.all(np.isfinite(right))
    samples = {mode: [] for mode in functions}
    for repeat in range(204):
        for mode in (("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")):
            start = time.perf_counter()
            jax.block_until_ready(functions[mode]())
            if repeat >= 4:
                samples[mode].append(time.perf_counter() - start)
    row = dict(step=step, equal_fields=len(jax.tree.leaves(outputs[0])),
               leaves_before=len(jax.tree.leaves(tree)), leaves_after=len(jax.tree.leaves(reduced())),
               samples_seconds=samples,
               median_ms={k: statistics.median(v) * 1000 for k, v in samples.items()})
    result.append(row)
    print("RESULT", step, row["median_ms"], row["leaves_before"], row["leaves_after"], flush=True)
Path("cases/gx3_5day_opt013/stress_check.json").write_text(json.dumps(result, indent=2))
