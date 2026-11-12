"""Analyze one capture without assuming aligned GPU/host clocks."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np

directory = Path(__file__).resolve().parent
root = directory.parent.parent
capture = json.loads((directory / "capture.json").read_text())
trace = next(directory.glob("profile/plugins/profile/*/*.trace.json.gz"))
events = json.load(gzip.open(trace))["traceEvents"]
gpu_pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and "/device:GPU:" in e["args"]["name"]}
gpu = sorted((e for e in events if e.get("ph") == "X" and e["pid"] in gpu_pids), key=lambda e: e["ts"])
host = [e for e in events if e.get("ph") == "X" and e["pid"] not in gpu_pids]
anchors = sorted((e for e in host if e["name"] == "clock_calibration"), key=lambda e: e["ts"])
probes = [e for e in gpu if e.get("args", {}).get("hlo_module") == "jit_clock_probe"]
assert len(anchors) == len(probes) == len(capture["clock_anchors"]) == 6
steps = sorted((e for e in host if e["name"] == "model_step"
                and 21 <= int(e["args"]["step"]) <= 39), key=lambda e: e["ts"])
assert len(steps) == 19
left, right = steps[0]["ts"], steps[-1]["ts"] + steps[-1]["dur"]
duration = right - left

# Host CUDA API timestamps agree with enclosing XLA calls, but GPU clocks
# fail the probe/launch consistency check (see check_clock.py). Assign GPU
# events by correlation ID, without aligning them to host stage intervals.
apis = {e["args"]["correlation_id"]: e for e in host
        if "device_id" in e.get("args", {}) and "correlation_id" in e["args"]}
first_gpu = {}
for e in gpu:
    first_gpu.setdefault(e.get("args", {}).get("correlation_id"), e)
selected = []
for e in gpu:
    e["start"], e["end"] = e["ts"], e["ts"] + e["dur"]
    e["kind"] = e["name"] if "memcpy_details" in e.get("args", {}) else "kernel"
    api = apis.get(e.get("args", {}).get("correlation_id"))
    if api is not None and left <= api["ts"] < right:
        e["step"] = next(int(s["args"]["step"]) for s in reversed(steps) if s["ts"] <= api["ts"])
        selected.append(e)
raw_left = min(e["start"] for e in selected)
raw_right = max(e["end"] for e in selected)
offsets = [(a["start_ns"] / 1000 + a["end_ns"] / 1000 - b["ts"] * 2 - b["dur"]) / 2
           for a, b in zip(capture["clock_anchors"], anchors)]
perf_offset = statistics.median(offsets)
clock = dict(status="GPU/host alignment rejected; no CPU/GPU idle overlap attribution",
             gpu_events_assigned_by="CUDA API correlation ID and host step interval",
             perf_to_host_trace_offset_us=perf_offset,
             perf_offset_spread_us=max(offsets)-min(offsets),
             unmatched_gpu_events=sum(e.get("args",{}).get("correlation_id") not in apis for e in gpu),
             note="GPU durations/gaps below use the raw GPU clock; percentages are estimates, not SM occupancy")


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def save_csv(name, rows):
    with (directory / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


busy = union((e["start"], e["end"]) for e in selected)
gaps = []
previous = raw_left
for a, b in busy:
    if a > previous:
        gaps.append((previous, a))
    previous = b
busy_us = sum(b - a for a, b in busy)
assert abs(busy_us + sum(b-a for a,b in gaps) - (raw_right-raw_left)) < .1
summary = dict(steps=[21,39], count=19, wall_ms=duration/1000,
               mean_step_ms=duration/19000, raw_gpu_busy_ms=busy_us/1000,
               estimated_gpu_busy_percent=busy_us/duration*100,
               raw_gpu_span_ms=(raw_right-raw_left)/1000,
               raw_gpu_gap_ms=sum(b-a for a,b in gaps)/1000,
               clock=clock, total_gpu_events=len(gpu), selected_gpu_events=len(selected))

categories = []
for kind in sorted({e["kind"] for e in selected}):
    rows = [e for e in selected if e["kind"] == kind]
    intervals = union((e["start"], e["end"]) for e in rows)
    categories.append(dict(kind=kind, count=len(rows), count_per_step=len(rows) / 19,
                           union_ms=sum(b - a for a, b in intervals) / 1000,
                           summed_event_ms=sum(e["dur"] for e in rows) / 1000))
summary["gpu_categories"] = categories
kernels = [e for e in selected if e["kind"] == "kernel"]
kernel_durations = [e["dur"] for e in kernels]
summary["kernel_duration_us"] = dict(zip(("median", "p90", "p99", "max"),
                                         map(float, np.percentile(kernel_durations, [50, 90, 99, 100]))))
summary["kernels_under_10us_percent"] = sum(d < 10 for d in kernel_durations) / len(kernels) * 100
summary["gap_bins"] = [dict(lower_us=lo, upper_us=hi, count=sum(lo <= b-a < hi for a,b in gaps),
                             total_ms=sum(b-a for a,b in gaps if lo <= b-a < hi) / 1000)
                       for lo, hi in [(0,10),(10,100),(100,1000),(1000,1e9)]]
summary["max_gap_ms"] = max(b - a for a,b in gaps) / 1000
module_groups = defaultdict(list)
for e in kernels:
    module_groups[e.get("args", {}).get("hlo_module", "unknown")].append(e)
modules = []
for module, rows in module_groups.items():
    intervals = union((e["start"], e["end"]) for e in rows)
    modules.append(dict(module=module, kernels=len(rows), kernels_per_step=len(rows)/19,
                        kernel_union_ms=sum(b-a for a,b in intervals)/1000,
                        kernel_ms_per_step=sum(b-a for a,b in intervals)/19000))
modules.sort(key=lambda row: -row["kernel_union_ms"])
save_csv("gpu_modules.csv", modules)
gpu_step_rows=[]
for step in steps:
    number=int(step["args"]["step"])
    rows=[e for e in selected if e["step"]==number]
    intervals=union((e["start"],e["end"]) for e in rows)
    gpu_step_rows.append(dict(step=number,host_wall_ms=step["dur"]/1000,
                              raw_gpu_busy_ms=sum(b-a for a,b in intervals)/1000,
                              gpu_events=len(rows)))
save_csv("gpu_steps.csv",gpu_step_rows)

calls = []
for row in capture["host_calls"]:
    a, b = row["start_ns"]/1000-perf_offset, row["end_ns"]/1000-perf_offset
    if left <= a < b <= right:
        calls.append(dict(name=row["name"], start=a, end=b, cpu_us=row["thread_cpu_ns"]/1000))
call_groups = defaultdict(list)
for row in calls:
    call_groups[row["name"]].append(row)
host_summary = []
for name, rows in call_groups.items():
    intervals = union((r["start"],r["end"]) for r in rows)
    host_summary.append(dict(name=name, calls=len(rows), wall_ms_per_step=sum(b-a for a,b in intervals)/19000,
                             thread_cpu_ms_per_step=sum(r["cpu_us"] for r in rows)/19000))
save_csv("host_scopes.csv", sorted(host_summary,key=lambda r:-r["wall_ms_per_step"]))

# API durations include driver waiting; nested host scopes must not be added.
api_groups = defaultdict(list)
for e in host:
    if not (left <= e["ts"] < e["ts"]+e["dur"] <= right):
        continue
    args = e.get("args", {})
    if "device_id" not in args or "correlation_id" not in args:
        continue
    if e["name"].startswith("cuGraphLaunch"):
        kind = "cuGraphLaunch"
    elif e["name"].startswith("cu") or "memcpy_details" in args:
        kind = e["name"]
    elif args["correlation_id"] in first_gpu:
        kind = "kernel launch API (kernel name in trace)"
    else:
        kind = e["name"]
    api_groups[kind].append(e)
api_summary = []
for name, rows in api_groups.items():
    intervals = union((e["ts"],e["ts"]+e["dur"]) for e in rows)
    api_summary.append(dict(name=name, calls=len(rows), calls_per_step=len(rows)/19,
                            union_ms_per_step=sum(b-a for a,b in intervals)/19000,
                            summed_ms_per_step=sum(e["dur"] for e in rows)/19000))
save_csv("cuda_api.csv", sorted(api_summary,key=lambda r:-r["union_ms_per_step"]))

scope_api = []
for name, scopes in call_groups.items():
    if name not in ("step_therm1", "step_therm2", "step_dyn_horiz", "step_dyn_ridge", "step_radiation", "history"):
        continue
    for kind, rows in api_groups.items():
        selected_apis = [e for e in rows if any(r["start"] <= e["ts"] < r["end"] for r in scopes)]
        if selected_apis:
            scope_api.append(dict(scope=name, api=kind, calls_per_step=len(selected_apis)/19,
                                  host_api_ms_per_step=sum(e["dur"] for e in selected_apis)/19000))
save_csv("scope_cuda_api.csv",scope_api)
copies = defaultdict(list)
for e in selected:
    if e["kind"] != "kernel":
        args = e["args"]
        size = int(re.search(r"size:(\d+)",args["memcpy_details"])[1])
        copies[(e["kind"],args.get("hlo_module","host transfer"),size)].append(e)
copy_rows = []
for (kind,module,size), rows in copies.items():
    copy_rows.append(dict(kind=kind,module=module,bytes_per_copy=size,calls_per_step=len(rows)/19,
                          bytes_per_step=size*len(rows)/19,device_ms_per_step=sum(e["dur"] for e in rows)/19000))
save_csv("transfers.csv",sorted(copy_rows,key=lambda r:(r["kind"],-r["calls_per_step"])))
summary["transfer_bytes_per_step"] = {kind:sum(r["bytes_per_step"] for r in copy_rows if r["kind"]==kind)
                                      for kind in ("MemcpyD2H","MemcpyH2D","MemcpyD2D")}

log = directory / "run" / capture["log"]
subprocess.run([sys.executable, str(root/"configuration/scripts/summarize_timing.py"),str(log),
                "--gpu-samples",str(directory/"gpu_samples.csv"),"--output",str(directory/"timing")],check=True)
stages = list(csv.DictReader((directory/"timing/stages.csv").open()))
stage_rows = []
for name in sorted({r["stage"] for r in stages}):
    rows = [r for r in stages if r["stage"]==name and 21<=int(r["step"])<=39]
    if not rows:
        continue
    intervals = [(float(r["start_monotonic"])*1e6-perf_offset,
                  float(r["end_monotonic"])*1e6-perf_offset) for r in rows]
    stage_rows.append(dict(stage=name, calls=len(rows),
                           execution_ms_per_step=sum(float(r["execution_seconds"]) for r in rows)*1000/19,
                           sync_ms_per_step=sum(float(r["sync_seconds"]) for r in rows)*1000/19))
save_csv("stage_window.csv",stage_rows)
text = log.read_text()
summary["timing_total"] = dict(re.findall(r"(\w+)=([^ ]+)", re.search(r"^TIMING_TOTAL completed=.*$",text,re.M)[0]))
step_rows = list(csv.DictReader((directory/"timing/steps.csv").open()))
assert [int(r["step"]) for r in step_rows] == list(range(1,121))
summary["outside_profile_mean_step_ms"] = statistics.mean(float(r["execution_seconds"])*1000 for r in step_rows
                                                           if 41<=int(r["step"])<=119)
summary["profile_window_compile_seconds"] = sum(float(r["compile_seconds"]) for r in step_rows if 21<=int(r["step"])<=39)
summary["profile_window_output_seconds"] = sum(float(r["output_seconds"]) for r in step_rows if 21<=int(r["step"])<=39)
samples = list(csv.DictReader((directory/"gpu_samples.csv").open(),skipinitialspace=True))
samples = [r for r in samples if left+1e6<=float(r["sample_monotonic"])*1e6-perf_offset<right-1e6]
summary["nvml_window_trimmed_1s"] = dict(samples=len(samples),gpu_mean=statistics.mean(float(r["utilization.gpu [%]"]) for r in samples),
    power_mean_w=statistics.mean(float(r["power.draw [W]"]) for r in samples),
    sm_clock_min_mhz=min(float(r["clocks.current.sm [MHz]"]) for r in samples),
    sm_clock_max_mhz=max(float(r["clocks.current.sm [MHz]"]) for r in samples))
reference = json.loads((directory.parent/"gx3_5day_therm2/candidate/warm3.json").read_text())
assert capture["output_sha256"] == reference["output_sha256"]
summary["output_sha256_matches_accepted_candidate"] = True
(directory/"summary.json").write_text(json.dumps(summary,indent=2))
save_csv("largest_gaps.csv",[dict(raw_gpu_start_us=a,raw_gpu_end_us=b,duration_ms=(b-a)/1000)
                             for a,b in sorted(gaps,key=lambda ab:ab[1]-ab[0],reverse=True)[:100]])

print(json.dumps(summary,indent=2))
