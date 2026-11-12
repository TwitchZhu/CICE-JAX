"""Inspect calibration feasibility and GPU launch timestamp contradictions."""
import gzip,json
from pathlib import Path
from scipy.optimize import linprog
import numpy as np
p=Path(__file__).resolve().parent
events=json.load(gzip.open(next(p.glob("profile/plugins/profile/*/*.trace.json.gz"))))["traceEvents"]
cpu=sorted([e for e in events if e.get("name")=="clock_calibration"],key=lambda e:e["ts"])
gpu_pids={e["pid"] for e in events if e.get("name")=="process_name" and "/device:GPU:" in e["args"]["name"]}
gpu=sorted([e for e in events if e.get("pid") in gpu_pids and e.get("ph")=="X"],key=lambda e:e["ts"])
probe=[e for e in gpu if e.get("args",{}).get("hlo_module")=="jit_clock_probe"]
g0,h0=probe[0]["ts"],cpu[0]["ts"]
A,b=[],[]
for c,g in zip(cpu,probe):
    A.extend([[-(g["ts"]-g0)/1e6,-1],[(g["ts"]+g["dur"]-g0)/1e6,1]])
    b.extend([-(c["ts"]-h0)/1e6,(c["ts"]+c["dur"]-h0)/1e6])
solutions=[]
for target in [0,5.6]:
    for sign in [-1,1]:
        r=linprog(np.array([target,1])*sign,A_ub=A,b_ub=b,bounds=[(.98,1.02),(-1,1)],method="highs")
        print(r.success,r.message,r.x);solutions.append(r.x)
alpha,beta=np.mean(solutions,axis=0)
api={e["args"]["correlation_id"]:e for e in events if e.get("pid") not in gpu_pids
     and "device_id" in e.get("args",{}) and "correlation_id" in e["args"]}
first={}
for e in gpu:first.setdefault(e.get("args",{}).get("correlation_id"),e)
violations=[]
for corr,g in first.items():
    if corr not in api:continue
    c=api[corr]
    mapped=h0+alpha*(g["ts"]-g0)+beta*1e6
    violations.append(dict(lead_us=c["ts"]-mapped,host=c,gpu=g))
    A.append([-(g["ts"]-g0)/1e6,-1])
    b.append(-(c["ts"]-h0)/1e6)
violations.sort(key=lambda r:-r["lead_us"])
feasible=linprog([0,0],A_ub=A,b_ub=b,bounds=[(.98,1.02),(-1,1)],method="highs",
                 options={"primal_feasibility_tolerance":1e-9})
result=dict(calibration_host=cpu,calibration_gpu=probe,affine_probe_solutions=[s.tolist() for s in solutions],
            all_constraints_feasible=bool(feasible.success),solver_status=feasible.message,
            correlated_launches=len(violations),probe_midpoint_violations=int(sum(v["lead_us"]>0 for v in violations)),
            worst_midpoint_violations=violations[:3],
            decision="Reject precise GPU/CPU alignment; use correlation IDs and separate clock domains")
(p/"clock_validation.json").write_text(json.dumps(result,indent=2))
print("All constraints feasible:",feasible.success,feasible.message)
print("mapping",alpha,beta,"violations",sum(v["lead_us"]>0 for v in violations),"pairs",len(violations))
print(json.dumps(violations[:8],indent=2))
