"""Describe nonpaired measurement contexts. No new speed experiment or proof run."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"

import argparse
import json
import math
import psutil
from statistics import median

from . import audit
from .feature import require


def summarize(forecast,values):
    ratios=[a/b for a,b in zip(forecast,values,strict=True) if b>0]
    return dict(n=len(values),positive_times=len(ratios),median_s=median(values),sum_s=math.fsum(values),
                forecast_lower=sum(x<y for x,y in zip(forecast,values,strict=True)),
                median_ratio_when_defined=median(ratios) if ratios else None)


def run():
    root=audit.HERE
    target=json.loads(audit.bound(root/"statistics.json"))
    document=json.loads(audit.bound(root/"observations.json",target["observations_sha256"]))
    t=[row["timing"]["formation"] for row in document["models"]]
    observations=[]
    for row in document["models"]:
        path=audit.PROOF/str(row["seed"])
        data=json.loads(audit.bound(path/"audit.json",row["audit_sha256"]))
        record=json.loads(audit.bound(path/"original/seal.json",data["digests"]["original/seal.json"]))
        signal=math.fsum(s["elapsed"] for s in record["signal_replay"])
        middle=math.fsum(s["elapsed"] for s in record["middle"]["cost"])
        half=math.fsum(s["half_s"] for s in record["signal_replay"])
        times=row["timing"]
        observations.append(dict(forecast=times["formation"],signal_elapsed=signal,
                    signal_half_inside=half,middle_elapsed=middle,signal_and_middle=signal+middle,
                    frontier_and_signal=signal+times["frontier_search"],
                    gate_candidate=times["gate_candidate"],gate_only_search=times["gate_search_generate"],
                    gate_whole=times["gate_total"],truth_status=times["truth_status"]))
    return dict(nonconfirmatory=True,source=audit.digest(audit.bound(root/"timing.py")),
                observations=target["observations_sha256"],
                comparisons={k:summarize(t,[r[k] for r in observations]) for k in observations[0]})


if __name__=="__main__":
    psutil.Process().cpu_affinity([18])
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    report=run()
    path=audit.HERE/"timing.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    require(json.loads(path.read_bytes())==report,"phase timing changed")
    print(report["comparisons"])
