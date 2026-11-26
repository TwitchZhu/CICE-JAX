"""Summarize therm1 and radiation CUDA dispatch from one JAX trace."""

import argparse
from collections import defaultdict
import gzip
import json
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
    function = max((event for event in host if event["name"] == f"PjitFunction({name})"),
                   key=lambda event: event["dur"], default=None)
    if function is None:
        raise ValueError(f"Missing host scope for {name}")
    start = function["ts"]
    host_scope = [
        event for event in host
        if event["pid"] == function["pid"] and event["tid"] == function["tid"]
        and start <= event["ts"] < start + function["dur"]
    ]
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
        "host_function_ms": function["dur"] / 1000,
        "gpu_span_ms": span_us / 1000,
        "gpu_active_ms": busy_us / 1000,
        "gpu_gap_ms": (span_us - busy_us) / 1000,
        "gpu_events": len(selected),
        "gpu_active_percent_of_span": 100 * busy_us / span_us,
        "cuda_graph_launches_in_host_scope": len(graph_launches),
        "cuda_graph_launch_host_ms": sum(event["dur"] for event in graph_launches) / 1000,
        "command_buffer_updates_in_host_scope": len(graph_updates),
        "command_buffer_update_host_ms": sum(event["dur"] for event in graph_updates) / 1000,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path)
    args = parser.parse_args()
    traces = sorted(args.profile_dir.glob("plugins/profile/*/*.trace.json.gz"))
    if len(traces) != 1:
        parser.error(f"Expected one XLA trace in {args.profile_dir}, found {len(traces)}")
    with gzip.open(traces[0], "rt", encoding="utf-8") as stream:
        # XLA can append an empty object to the event list.
        events = [
            event for event in json.load(stream)["traceEvents"]
            if isinstance(event, dict) and isinstance(event.get("name"), str)
        ]
    gpu_pids = {event["pid"] for event in events if event["name"] == "process_name"
                and "/device:GPU:" in event.get("args", {}).get("name", "")}
    intervals = [event for event in events if event.get("ph") == "X" and event.get("dur", 0) > 0]
    gpu = sorted((event for event in intervals if event["pid"] in gpu_pids), key=lambda event: event["ts"])
    host = [event for event in intervals if event["pid"] not in gpu_pids]
    host_by_id = defaultdict(list)
    for event in host:
        if correlation(event) is not None and event["name"].startswith("cu"):
            host_by_id[correlation(event)].append(event)
    summary = {
        "trace": traces[0].relative_to(args.profile_dir).as_posix(),
        "notes": [
            "GPU activity is the union of device intervals within each module.",
            "Host CUDA calls are matched by correlation ID with durations on their own clock.",
            "Neighboring events alone do not establish the cause of a gap.",
            "Fused events without a retained JAX name scope are unattributed.",
        ],
        "therm1": summarize_module("_therm1_compiled", host, gpu, host_by_id),
        "radiation": summarize_module("_step_radiation_compiled", host, gpu, host_by_id),
    }
    output = args.profile_dir / "dispatch_trace.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
