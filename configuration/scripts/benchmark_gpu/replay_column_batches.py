"""Compare column batches on trusted therm1 or radiation argument captures."""

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import pickle
import runpy
from statistics import median
import sys
from time import perf_counter


def capture_case():
    parser = argparse.ArgumentParser(description="Capture column inputs from a fresh case.")
    parser.add_argument("runner", type=Path, help="Generated run.py from a fresh case")
    parser.add_argument("--steps", nargs="+", type=int, default=(30,))
    cli = sys.argv[2:]
    separator = cli.index("--") if "--" in cli else len(cli)
    args = parser.parse_args(cli[:separator])
    if any(step < 1 for step in args.steps):
        parser.error("Capture steps must be positive")
    runner = args.runner.resolve()
    case = runner.parent
    source = (case / json.loads((case / "case.json").read_text(encoding="utf-8"))["source"]).resolve()
    if any(case.glob("cice.runlog.*")) or list(case.glob("*_step*.pkl.gz")):
        parser.error("Create a fresh case for capture")
    runner_args = cli[separator + 1:]
    if any(arg.partition("=")[0] in ("--verify-column-step", "--profile-picard")
           for arg in runner_args):
        parser.error("Capture requires the ordinary therm1 and radiation paths")

    sys.path.insert(0, str(source))
    os.environ["JAX_PLATFORMS"] = "cuda"
    import jax

    jax.config.update("jax_enable_x64", True)
    from cicecore.cicedyn.general import ice_step_mod
    from cicecore.shared import ice_calendar

    captured = set()

    def capture_arguments(function, module):
        def wrapped(*values):
            step = int(ice_calendar.istep1)
            if step in args.steps:
                path = case / f"{module}_step{step}.pkl.gz"
                with path.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb") as archive:
                    pickle.dump(jax.device_get(values), archive, protocol=pickle.HIGHEST_PROTOCOL)
                captured.add((module, step))
            return function(*values)
        return wrapped

    ice_step_mod._therm1_compiled = capture_arguments(ice_step_mod._therm1_compiled, "therm1")
    ice_step_mod._step_radiation_compiled = capture_arguments(
        ice_step_mod._step_radiation_compiled, "radiation")
    sys.argv = [str(runner), *runner_args]
    runpy.run_path(str(runner), run_name="__main__")
    missing = {(module, step) for step in args.steps for module in ("therm1", "radiation")} - captured
    if missing:
        raise ValueError(f"Missing module/step captures: {sorted(missing)}")
    return 0


def trace_module(profile, name):
    from summarize_dispatch_trace import correlation, summarize_module

    traces = list(profile.glob("plugins/profile/*/*.trace.json.gz"))
    if len(traces) != 1:
        return {"error": f"Expected one XLA JSON trace, found {len(traces)}"}
    with gzip.open(traces[0], "rt", encoding="utf-8") as stream:
        events = [event for event in json.load(stream)["traceEvents"] if event.get("name")]
    gpu_pids = {event["pid"] for event in events if event["name"] == "process_name"
                and "/device:GPU:" in event.get("args", {}).get("name", "")}
    intervals = [event for event in events if event.get("ph") == "X" and event.get("dur", 0) > 0]
    gpu = sorted((event for event in intervals if event["pid"] in gpu_pids),
                 key=lambda event: event["ts"])
    host = [event for event in intervals if event["pid"] not in gpu_pids]
    calls = defaultdict(list)
    for event in host:
        if event["name"].startswith("cu") and correlation(event) is not None:
            calls[correlation(event)].append(event)
    try:
        return summarize_module(name, host, gpu, calls)
    except ValueError as error:
        return {"error": str(error)}


def main():
    if sys.argv[1:2] == ["capture"]:
        return capture_case()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=("therm1", "radiation"))
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--profile", action="store_true",
                        help="Record a separate trace per variant after timing.")
    parser.add_argument("--picard-stats", action="store_true",
                        help="Measure first/retry convergence in separate therm1 calls.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples requires a positive count")
    if args.picard_stats and args.module != "therm1":
        parser.error("--picard-stats requires therm1")
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import jax
    import jax.numpy as jnp
    import numpy as np

    from cicecore.cicedyn.general import ice_step_mod
    from icepack.columnphysics.icepack_therm_vertical import icepack_step_therm1_batch

    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() not in ("cuda", "gpu"):
        parser.error("Use a CUDA-enabled JAX environment")
    if args.module == "therm1":
        batches = {"baseline": (4096, 4), "candidate": (8192, 2)}
        run = ice_step_mod._therm1_compiled
    else:
        batches = {"baseline": 16384, "candidate": 32768}
        run = ice_step_mod._step_radiation_compiled

    report = {
        "module": args.module, "jax": jax.__version__,
        "device": jax.devices()[0].device_kind, "batches": batches, "captures": [],
    }
    for capture_index, capture in enumerate(args.capture):
        # Captures store the positional arguments of the corresponding JIT entry.
        with gzip.open(capture, "rb") as stream:
            values = list(pickle.load(stream))
        expected = (16,) if args.module == "therm1" else (6, 7)
        if len(values) not in expected:
            raise ValueError(f"{capture}: unexpected {args.module} capture argument count")

        if args.module == "therm1":
            for index in (0, 1, 2, 3, 4, 5, 13):
                values[index] = jax.device_put(values[index])
        else:
            values[0] = jax.device_put(values[0])
            if len(values) == 6:
                values.append(True)

        inputs, outputs, setup_seconds = {}, {}, {}
        for label, batch in batches.items():
            variant = list(values)
            if args.module == "therm1":
                capacity, background_groups = batch
                options = dict(
                    values[11], profile_picard=False, picard_batch_stop=True,
                    picard_merge_snow=True, therm1_active_capacity=capacity,
                    therm1_coalesce_background=True,
                    therm1_background_group_size=background_groups,
                )
                if options["ktherm"] != 2:
                    raise ValueError(f"{capture}: replay requires ktherm=2")
                variant[11] = tuple(sorted(options.items()))
            else:
                variant[5:7] = [batch, True]
            inputs[label] = variant
            started = perf_counter()
            outputs[label] = jax.device_get(jax.block_until_ready(run(*variant)))
            setup_seconds[label] = perf_counter() - started

        reference, reference_tree = jax.tree_util.tree_flatten_with_path(outputs["baseline"])
        candidate, candidate_tree = jax.tree_util.tree_flatten_with_path(outputs["candidate"])
        if reference_tree != candidate_tree:
            raise ValueError(f"{capture}: outputs have different structure")
        mismatches = []
        for (path, left), (_, right) in zip(reference, candidate):
            finite = np.isfinite(left).all() and np.isfinite(right).all()
            if finite and left.dtype == right.dtype and np.array_equal(left, right):
                continue
            mismatch = {"field": jax.tree_util.keystr(path),
                        "baseline_dtype": str(left.dtype), "candidate_dtype": str(right.dtype),
                        "baseline_shape": left.shape, "candidate_shape": right.shape,
                        "finite": bool(finite)}
            if left.shape == right.shape:
                unequal = left != right
                locations = np.nonzero(np.atleast_1d(unequal))
                mismatch["different_values"] = int(np.count_nonzero(unequal))
                if locations[0].size:
                    mismatch["first_index"] = [int(axis[0]) for axis in locations] if left.ndim else []
                if np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number):
                    difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
                    if np.isfinite(difference).all():
                        mismatch["max_abs"] = float(np.max(difference, initial=0.0))
            mismatches.append(mismatch)

        samples = {label: [] for label in inputs}
        labels = tuple(inputs)
        for repeat in range(args.samples + 4):
            for label in labels if repeat % 2 == 0 else reversed(labels):
                started = perf_counter()
                jax.block_until_ready(run(*inputs[label]))
                if repeat >= 4:
                    samples[label].append(1000 * (perf_counter() - started))

        result = {
            "capture": str(capture), "first_call_and_copy_seconds": setup_seconds,
            "output_fields": len(reference), "exact": not mismatches, "mismatches": mismatches,
            "median_ms": {label: median(values) for label, values in samples.items()},
            "samples_ms": samples,
        }
        if args.profile:
            traces, attribution = {}, {}
            for label, variant in inputs.items():
                profile = args.output.with_suffix(".profiles") / f"{capture_index}-{label}"
                profile.mkdir(parents=True, exist_ok=False)
                with jax.profiler.trace(str(profile)):
                    jax.block_until_ready(run(*variant))
                traces[label] = str(profile)
                attribution[label] = trace_module(profile, run.__name__)
            result["traces"] = traces
            result["trace_attribution"] = attribution

        if args.picard_stats:
            stats = {}
            for label, variant in inputs.items():
                options = dict(variant[11], profile_picard=True)
                fields, valid = ice_step_mod._therm1_prepare(
                    *variant[:11], bool(options["snwgrain"]), bool(options["picard_batch_stop"]),
                    variant[12])
                column = variant[2]
                nfsd = variant[10]
                advanced, _, _ = icepack_step_therm1_batch(
                    variant[14], variant[15], fields, options, variant[13],
                    column["floe_rad_c"] if nfsd else None,
                    column["floe_binwidth"] if nfsd else None)
                histograms, unconverged = jax.device_get(
                    ice_step_mod._picard_iteration_summary(advanced["picard_iterations"], valid))
                stats[label] = {"histograms": histograms.tolist(),
                                "unconverged_by_category_and_attempt": unconverged.tolist(),
                                "total_iterations": int(np.sum(histograms * np.arange(101)))}
            result["picard_stats"] = stats
        report["captures"].append(result)
        print(f"{capture}: {result['median_ms']}, exact={result['exact']}", flush=True)

    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return int(any(not result["exact"] for result in report["captures"]))


if __name__ == "__main__":
    raise SystemExit(main())
