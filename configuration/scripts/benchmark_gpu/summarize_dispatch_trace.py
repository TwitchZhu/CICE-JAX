"""Summarize physical-step GPU activity and therm1/radiation CUDA dispatch."""

import argparse
from collections import defaultdict
import gzip
import json
import mmap
from pathlib import Path
import re


def correlation(event):
    return event.get("args", {}).get("correlation_id")


def gpu_scope(event):
    args = event.get("args", {})
    scopes = re.findall(r"(?:^|/)((?:therm1|picard|radiation)_[a-z_]+)(?=/|$)",
                        args.get("name", ""))
    return "/".join(dict.fromkeys(scopes)) or "unattributed"


def transfer_bytes(event):
    details = event.get("args", {}).get("memcpy_details", "")
    match = re.search(r"\bsize:(\d+)", details)
    return int(match[1]) if match else 0


def event_context(event, host_by_id):
    args = event.get("args", {})
    return {
        "name": event["name"],
        "scope": gpu_scope(event),
        "hlo_op": args.get("hlo_op"),
        "gpu_us": event["dur"],
        "correlation_id": correlation(event),
        "host_cuda_calls": [
            {"name": call["name"], "host_us": call["dur"]}
            for call in host_by_id[correlation(event)]
        ] if correlation(event) in host_by_id else [],
    }


def summarize_module(name, host, gpu, host_by_id):
    # JAX 0.9.2 still emits this exact frame. PjRt Execute spans are shared
    # by unrelated executables and do not provide their module names.
    function = max((event for event in host if event["name"] == f"PjitFunction({name})"),
                   key=lambda event: event["dur"], default=None)
    host_scope = [
        event for event in host
        if event["pid"] == function["pid"] and event["tid"] == function["tid"]
        and function["ts"] <= event["ts"] < function["ts"] + function["dur"]
    ] if function is not None else []
    module = f"jit_{name}"
    host_ids = {correlation(event) for event in host_scope if correlation(event) is not None}
    selected = [
        event for event in gpu
        if event.get("args", {}).get("hlo_module") == module
        or (not event.get("args", {}).get("hlo_module") and correlation(event) in host_ids)
    ]
    if not selected:
        raise ValueError(f"Missing GPU events for {name}")

    scopes = defaultdict(lambda: defaultdict(list))
    gaps = []
    busy_us = 0.0
    last = selected[0]
    end = last["ts"]
    for event in selected:
        kind = event["name"] if event["name"].startswith(("Memcpy", "Memset")) else "kernel"
        scopes[gpu_scope(event)][kind].append(event)
        start = event["ts"]
        if start > end:
            gaps.append((start - end, last, event))
        finish = start + event["dur"]
        if finish > end:
            busy_us += finish - max(start, end)
            end, last = finish, event

    graph_launches = [event for event in host_scope if event["name"].startswith("cuGraphLaunch")]
    graph_updates = [event for event in host_scope if event["name"] == "command_buffer::update"]
    updates_before_launch = {}
    pending_update = None
    for event in sorted(graph_updates + graph_launches, key=lambda entry: entry["ts"]):
        if event["name"] == "command_buffer::update":
            pending_update = event
        elif pending_update is not None:
            if pending_update["ts"] + pending_update["dur"] <= event["ts"]:
                updates_before_launch[correlation(event)] = pending_update["dur"]
            pending_update = None
    kernels = [event for event in selected if not event["name"].startswith(("Memcpy", "Memset"))]
    standalone_ids = {
        correlation(event) for event in kernels if correlation(event) is not None
        and event.get("args", {}).get("cuda_graph_id") in (None, "", "0", 0)
    }
    readbacks = []
    for index, event in enumerate(selected):
        if event["name"] != "MemcpyD2H":
            continue
        readbacks.append({
            **event_context(event, host_by_id),
            "bytes": transfer_bytes(event),
            "previous_gpu_scope": gpu_scope(selected[index - 1]) if index > 0 else None,
            "next_gpu_scope": gpu_scope(selected[index + 1]) if index + 1 < len(selected) else None,
        })

    span_us = end - selected[0]["ts"]
    largest_gaps = []
    for gap, before, after in sorted(gaps, key=lambda item: item[0], reverse=True)[:20]:
        largest_gaps.append({
            "gap_us": gap,
            "before": event_context(before, host_by_id),
            "after": event_context(after, host_by_id),
            "host_update_before_next_graph_launch_us": updates_before_launch.get(correlation(after)),
        })
    return {
        "status": "measured" if function is not None else "device_only",
        "host_scope_status": "measured" if function is not None else "unavailable",
        "host_scope_reason": None if function is not None else
            f"Missing PjitFunction({name}); device attribution uses exact HLO module labels",
        "host_function_ms": function["dur"] / 1000 if function is not None else None,
        "gpu_span_ms": span_us / 1000,
        "gpu_active_ms": busy_us / 1000,
        "gpu_gap_ms": (span_us - busy_us) / 1000,
        "gpu_events": len(selected),
        "gpu_active_percent_of_span": 100 * busy_us / span_us,
        "cuda_graph_launches_in_host_scope": len(graph_launches) if host_scope else None,
        "cuda_graph_launch_host_ms": sum(event["dur"] for event in graph_launches) / 1000
            if host_scope else None,
        "command_buffer_updates_in_host_scope": len(graph_updates) if host_scope else None,
        "command_buffer_update_host_ms": sum(event["dur"] for event in graph_updates) / 1000
            if host_scope else None,
        "standalone_kernel_correlation_ids": len(standalone_ids),
        "scopes": {
            scope: {
                kind: {
                    "events": len(group),
                    "gpu_ms_sum": sum(event["dur"] for event in group) / 1000,
                    "events_below_10_us": sum(event["dur"] < 10 for event in group),
                    "bytes": sum(transfer_bytes(event) for event in group),
                }
                for kind, group in sorted(kinds.items())
            }
            for scope, kinds in sorted(scopes.items())
        },
        "readbacks": readbacks,
        "largest_gaps": largest_gaps,
    }


def load_trace(profile_dir):
    """Read host events and raw CUDA activity for whole-step and module reports."""
    traces = sorted(profile_dir.glob("plugins/profile/*/*.trace.json.gz"))
    if len(traces) != 1:
        raise ValueError(f"Expected one XLA trace in {profile_dir}, found {len(traces)}")
    trace = traces[0]
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
        if not isinstance(document, dict) or not isinstance(document.get("traceEvents"), list):
            raise ValueError(f"Missing traceEvents array in {trace}")
        # XLA can append an empty object to the event list.
        events = [
            event for event in document["traceEvents"]
            if isinstance(event, dict) and isinstance(event.get("name"), str)
        ]
    gpu_pids = {event["pid"] for event in events if event["name"] == "process_name"
                and "/device:GPU:" in event.get("args", {}).get("name", "")}
    # CUPTI names its raw activity tracks "Stream #id(...)". Other GPU
    # tracks can show derived steps or scopes, whose spans are not device work.
    stream_tracks = {
        (event["pid"], event["tid"]) for event in events
        if event["name"] == "thread_name" and event.get("pid") in gpu_pids
        and re.match(r"^Stream #\d+(?:\(|$)", event.get("args", {}).get("name", ""))
    }
    trace_issues = []
    if not gpu_pids:
        trace_issues.append("No GPU device tracks found in the trace")
    elif not stream_tracks:
        trace_issues.append("No raw CUDA stream tracks found in the GPU device planes")
    xplanes = sorted(trace.parent.glob("*.xplane.pb"))
    for xplane in xplanes:
        if xplane.stat().st_size:
            with xplane.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if data.find(b"Detected GPU events dropped on ") >= 0:
                    trace_issues.append("XLA recorded dropped GPU events in the XPlane trace")
                    break
    # The JSON exporter caps events for the trace viewer even when the
    # underlying XPlane collection completed.
    if sum(event.get("ph") == "X" for event in events) >= 1_000_000:
        trace_issues.append("Trace reached the XLA JSON viewer's default event limit")
    intervals = [event for event in events if event.get("ph") == "X" and event.get("dur", 0) > 0]
    gpu = sorted((event for event in intervals if (event["pid"], event["tid"]) in stream_tracks),
                 key=lambda event: event["ts"])
    if stream_tracks and not gpu:
        trace_issues.append("Raw CUDA stream tracks contain no timed device events")
    host = [event for event in intervals if event["pid"] not in gpu_pids]
    host_by_id = defaultdict(list)
    for event in host:
        if correlation(event) is not None and event["name"].startswith("cu"):
            host_by_id[correlation(event)].append(event)
    return trace, host, gpu, host_by_id, trace_issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--physics-only", action="store_true",
                        help="Report physics steps without requiring therm1 or radiation trace scopes.")
    parser.add_argument("--expect-physics-steps", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Check that all physics steps in the requested capture range are present.")
    args = parser.parse_args()
    if args.expect_physics_steps and not 1 <= args.expect_physics_steps[0] <= args.expect_physics_steps[1]:
        parser.error("Expected step range requires 1 <= FIRST <= LAST")
    try:
        trace, host, gpu, host_by_id, trace_issues = load_trace(args.profile_dir)
    except (ValueError, OSError, EOFError) as error:
        parser.error(str(error))
    physics_steps = []
    for event in sorted((entry for entry in host if entry["name"] == "physics_step"),
                        key=lambda entry: entry["ts"]):
        step = event.get("args", {}).get("step_num")
        if not re.fullmatch(r"[1-9]\d*", str(step)):
            trace_issues.append("A physics_step marker has a missing or invalid step_num")
            continue
        # The marker includes the physics completion barrier. Restrict the
        # union to its interval so forcing, status checks and output stay out.
        start = event["ts"]
        stop = start + event["dur"]
        end = start
        busy_us = 0.0
        gpu_events = 0
        crosses_boundary = False
        for activity in gpu:
            if activity["ts"] >= stop:
                break
            finish = min(stop, activity["ts"] + activity["dur"])
            if finish <= start:
                continue
            if activity["ts"] < start or activity["ts"] + activity["dur"] > stop:
                crosses_boundary = True
            gpu_events += 1
            if finish > end:
                busy_us += finish - max(end, activity["ts"])
                end = finish
        reason = None
        if trace_issues:
            reason = ". ".join(trace_issues)
        elif not gpu_events:
            reason = "No timed GPU events fall inside this physics_step marker"
        elif crosses_boundary:
            reason = "A GPU event crosses the synchronized physics_step boundary"
        physics_steps.append({
            "step": int(step),
            "status": "measured" if reason is None else "unavailable",
            "reason": reason,
            "physics_span_ms": event["dur"] / 1000,
            "gpu_active_ms": busy_us / 1000 if reason is None else None,
            "gpu_idle_ms": (event["dur"] - busy_us) / 1000 if reason is None else None,
            "gpu_active_percent": 100 * busy_us / event["dur"] if reason is None else None,
            "gpu_events": gpu_events,
        })
    coverage_issues = trace_issues.copy()
    observed_steps = [row["step"] for row in physics_steps]
    if not observed_steps:
        coverage_issues.append("No valid physics_step markers found in the trace")
    elif any(b != a + 1 for a, b in zip(observed_steps, observed_steps[1:])):
        coverage_issues.append("Physics step markers are duplicated or nonconsecutive")
    if args.expect_physics_steps:
        first, last = args.expect_physics_steps
        if observed_steps != list(range(first, last + 1)):
            coverage_issues.append(f"Expected physics steps {first} through {last}, found {observed_steps}")
    measured_steps = sum(row["status"] == "measured" for row in physics_steps)
    if measured_steps < len(physics_steps):
        coverage_issues.append("One or more physics steps lack complete GPU activity")
    summary = {
        "trace": trace.relative_to(args.profile_dir).as_posix(),
        "notes": [
            "GPU activity is the union of device intervals within each module.",
            "Physics-step coverage is the union of traced device intervals inside the physics_step marker. "
            "It includes transfers and uses the profiler's aligned host/device timeline.",
            "Host CUDA calls are matched by correlation ID with durations on their own clock.",
            "Neighboring events alone do not establish the cause of a gap.",
            "Fused events without a retained JAX name scope are unattributed.",
        ],
        "physics_steps": physics_steps,
        "physics_coverage": {
            "status": ("unavailable" if not measured_steps else
                       "partial" if coverage_issues else "measured"),
            "issues": coverage_issues,
        },
    }
    if not args.physics_only:
        for label, name in (("therm1", "_therm1_compiled"), ("radiation", "_step_radiation_compiled")):
            try:
                if trace_issues:
                    raise ValueError(". ".join(trace_issues))
                summary[label] = summarize_module(name, host, gpu, host_by_id)
            except ValueError as error:
                summary[label] = {"status": "unavailable", "reason": str(error)}
    output = args.profile_dir / "dispatch_trace.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
