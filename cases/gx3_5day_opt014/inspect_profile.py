"""Assign late-step device work by correlation ID, without aligning clocks."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
args = parser.parse_args()
case = Path("cases/gx3_5day_opt014") / args.label
trace = next(case.glob("profile/plugins/profile/*/*.trace.json.gz"))
with gzip.open(trace, "rt") as stream:
    events = json.load(stream)["traceEvents"]
gpu_ids = {e["pid"] for e in events if e.get("name") == "process_name"
           and "/device:GPU:" in e.get("args", {}).get("name", "")}
gpu = [e for e in events if e.get("ph")=="X" and e["pid"] in gpu_ids]
host = [e for e in events if e.get("ph")=="X" and e["pid"] not in gpu_ids]
steps = [e for e in host if e["name"]=="physics_step"]
print("Step metadata", [(e["name"],e.get("args")) for e in steps], flush=True)
selected_steps = [e for e in steps if 31 <= int(e["args"]["step_num"]) <= 60]
assert selected_steps, "Missing physics step events"
last_traced = max(int(e["args"]["step_num"]) for e in selected_steps)
discarded_tail = last_traced if last_traced < 60 else None
if discarded_tail is not None:
    # The last host scope can exist even when its GPU events were truncated.
    selected_steps = [e for e in selected_steps if int(e["args"]["step_num"]) < discarded_tail]
observed = sorted(int(e["args"]["step_num"]) for e in selected_steps)
count = len(selected_steps)
left = min(e["ts"] for e in selected_steps)
right = max(e["ts"]+e["dur"] for e in selected_steps)
apis = {e["args"]["correlation_id"]:e for e in host
        if "device_id" in e.get("args",{}) and "correlation_id" in e["args"]}
selected = [e for e in gpu if e.get("args",{}).get("correlation_id") in apis
            and left<=apis[e["args"]["correlation_id"]]["ts"]<right]
assert selected, "No correlated GPU events"
groups = defaultdict(list)
for e in selected:
    if "memcpy_details" not in e.get("args",{}):
        groups[e.get("args",{}).get("hlo_module","unknown")].append(e)
rows=[]
for name, group in groups.items():
    intervals=[]
    for e in sorted(group,key=lambda e:e["ts"]):
        start,end=e["ts"],e["ts"]+e["dur"]
        if intervals and start<=intervals[-1][1]:
            intervals[-1][1]=max(end,intervals[-1][1])
        else:
            intervals.append([start,end])
    rows.append(dict(module=name,kernels_per_step=len(group)/count,
                     kernel_union_ms_per_step=sum(b-a for a,b in intervals)/(count*1000)))
rows.sort(key=lambda r:-r["kernel_union_ms_per_step"])
sync=[e for e in host if e["name"]=="cuStreamSynchronize" and left<=e["ts"]<right]
kernels=[e for group in groups.values() for e in group]
scopes={}
for name in ("step_therm1","step_therm2","step_dyn_horiz","step_dyn_ridge","step_radiation","init_history_dyn"):
    matches=[e for e in host if e["name"]==name and left<=e["ts"]<right]
    if matches:
        scopes[name]=dict(calls=len(matches),host_ms_per_step=sum(e["dur"] for e in matches)/(count*1000),
                         sync_per_step=sum(any(s["ts"]<=e["ts"]<s["ts"]+s["dur"] for s in matches) for e in sync)/count)
summary=dict(requested_steps=[31,60],steps=observed,discarded_partial_tail=discarded_tail,missing_steps=sorted(set(range(31,61))-set(observed)),trace=str(trace),gpu_events=len(gpu),correlated_events=len(selected),
             last_traced_step=max(int(e["args"]["step_num"]) for e in steps),
             host_window_ms=(right-left)/1000,modules=rows,host_scopes=scopes,
             kernels_per_step=len(kernels)/count,kernel_median_us=statistics.median(e["dur"] for e in kernels),
             kernels_under_10us_percent=100*sum(e["dur"]<10 for e in kernels)/len(kernels),
             stream_sync_per_step=len(sync)/count,
             note="Device durations use their own clock; no GPU idle cause or SM occupancy inferred. Only observed steps are summarized: the requested trace was truncated. Full steps 31-60 stage timing is available in the run log. Detailed synchronization affects these diagnostic timings; intervening host work is included.")
(case/"profile_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ("modules",)},indent=2))
print(json.dumps(rows[:12],indent=2))
