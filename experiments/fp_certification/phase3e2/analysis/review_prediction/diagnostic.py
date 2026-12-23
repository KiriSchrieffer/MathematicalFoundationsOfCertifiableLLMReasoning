"""Post-hoc interpretation controls only. No changes to the frozen estimators."""
import os
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env]="1"

import argparse
import csv
from io import StringIO
import json
import math
import psutil
from statistics import median
import numpy as np

from . import audit,statistics as st
from .feature import require,load


def directional_scale(w):
    # Sufficient control on maximum per-position approximate loss. It is
    # diagnostic binary64 arithmetic, not an interval certificate for FP32.
    u=2.**-24
    g=(1+u)**32-1
    k=(1+u)**38-1
    r=w["E"]+w["P"][3]
    X=w["P"][:,None,:]+w["E"][None,:,:]
    z=abs(X@w["V"])@abs(w["O"])
    R=float((abs(r)@abs(w["U"])).max())
    Z=float((z@abs(w["U"])).max())
    return 2*(u+g*(1+u))*R+2*(k+g*(1+k))*Z


def run():
    folder=audit.HERE
    raw=audit.bound(folder/"observations.json")
    report=json.loads(audit.bound(folder/"statistics.json"))
    require(audit.digest(raw)==report["observations_sha256"],"observation binding")
    held=json.loads(raw)["models"]
    prior=json.loads(audit.bound(audit.HIST/"freeze.json",audit.P7))
    def old(name):
        filename="results/"+name+".csv"
        raw=audit.bound(audit.HIST/filename,prior["sha256"][filename])
        return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    historical=old("training")
    features=old("features")
    for row,col in zip(historical,features,strict=True):
        require(all(row[k]==col[k] for k in ("cohort","seed","weights")),"wrong historical record")
        require(float(row["numeric_gap"])==max(0,int(col["proxy_row_narrow"])-int(col["proxy_row_micro"]))
            and float(row["residual_gap"])==int(col["proxy_primary_signal"])+int(col["proxy_row_micro"])
            and float(row["proxy_primary_opportunity"])==int(col["proxy_primary_middle"])-int(col["proxy_primary_signal"])
            and float(row["proxy_row_last_narrow"])==int(col["proxy_row_last_narrow"]),"historical proxy")
    upper=[]
    for row in held:
        path=audit.TRAIN/str(row["seed"])
        training=json.loads(audit.bound(path/"training.json",row["training_hash"]))
        x,key,marks=load(audit.bound(path/"model.npz",training["sha256"]))
        require(key==row["forecast"]["weights"],"weight file mismatch")
        upper.append(directional_scale(x))
    require(max(upper)<.01,"geometric screening cannot imply all narrow events")
    ranges={}
    for term in ("numeric_gap","residual_gap","proxy_primary_opportunity","proxy_row_last_narrow"):
        x=[float(row[term]) for row in historical]
        z=[row["forecast"]["support"][term] for row in held]
        ranges[term]=dict(old=[min(x),max(x)],new=[min(z),max(z)],
                          outside=sum(q<min(x) or q>max(x) for q in z))
    detail=list(csv.DictReader(StringIO(audit.bound(folder/"predictions.csv",
                report["details_sha256"]).decode("utf8"))))
    targets={}
    for target in st.TARGETS:
        rows=[r for r in detail if r["target"]==target]
        truth=[int(r["truth"]) for r in rows]
        normalized=[st.transform(v) for v in truth]
        loss=lambda k:[(st.transform(float(r[k]))-y)**2 for r,y in zip(rows,normalized,strict=True)]
        fitted=loss("structural")
        minima={}
        for method in (*st.BASE,"raw_proxy","zero"):
            delta=[x-y for x,y in zip(loss(method),fitted,strict=True)]
            minima[method]=dict(minimum_loo_mean=(math.fsum(delta)-max(delta))/(len(delta)-1),
                        maximum_loo_mean=(math.fsum(delta)-min(delta))/(len(delta)-1),
                        median_delta=median(delta),max_single_gain=max(delta))
        raw=[int(r["raw_proxy"]) for r in rows]
        fitted=[float(r["structural"]) for r in rows]
        exact_positive=sum(u==v and v>0 for u,v in zip(raw,truth))
        recovered=[r["values"]["strict"]-r["values"]["prior"] for r in held]
        targets[target]=dict(raw_exact_nonzero=exact_positive,raw_exact_zero=sum(u==v==0 for u,v in zip(raw,truth)),
                  raw_vs_fitted_rho=st.rho(raw,fitted),residual_correct_rho=st.rho(recovered,truth),
                  influence=minima)
    return dict(nonconfirmatory=True,old_joined=len(historical),features=ranges,
                row_loss_bound=dict(min=min(upper),median=median(upper),max=max(upper)),
                targets=targets,source=audit.digest(audit.bound(folder/"diagnostic.py")))


if __name__=="__main__":
    psutil.Process().cpu_affinity([18])
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=run()
    target=audit.HERE/"diagnostic.json"
    if args.write:
        with target.open("x",encoding="utf8",newline="\n") as out:
            json.dump(result,out,indent=2,allow_nan=False)
            out.write("\n")
    require(json.loads(target.read_bytes())==result,"changed diagnostics")
    print(result["row_loss_bound"],result["features"])
    for k,v in result["targets"].items():
        print(k,v["raw_exact_nonzero"],v["raw_exact_zero"],v["raw_vs_fitted_rho"],
              v["residual_correct_rho"],v["influence"]["zero"])
