"""Independent calculations from frozen historical rows and the 96-model replay.

The scalar signed log transform, augmented least-squares fit, exact rational
one-sided tails, stable midranks and step-down correction do not import the
producer's forecasting or statistical implementation.
"""
import os
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env]="1"
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import groupby
import math
from pathlib import Path
import statistics as st
import json
import numpy as np
import psutil

from . import audit
from .feature import wire,require

HERE=Path(__file__).resolve().parent
COUNT=audit.D
TARGETS=("split","H","frontier","headroom")
BASE=("constant","accuracy","margin","prior","joint")
SET=(*BASE,"zero","structural")
SEED=2026122207


def transform(x):
    return (-1 if x<0 else 1)*math.log1p(abs(x))


def old_fit(params,rows,held):
    require(len(rows)==params["size"]==183 and len({r["weights"] for r in rows})==183,
            "historical cohort")
    require(not ({r["weights"] for r in rows}&{r["forecast"]["weights"] for r in held}),"same weights")
    require(not ({int(r["seed"]) for r in rows}&{r["seed"] for r in held}),"reused seed")
    require(sum(r["cohort"]=="official" for r in rows)==151,"historical source")
    # A weighted least-squares design with explicit unpenalized intercept.
    # The lower identity block penalizes standardized slopes by one.
    worst=0.
    n=0
    for target in TARGETS:
        for method in (*BASE,"structural"):
            record=params["fit"][target][method]
            features=(params["predictors"][target] if method=="structural" else params["comparators"][method])
            require(set(record["coefficients"])==set(features),"configuration")
            X=np.asarray([[transform(float(r[k])) for k in features] for r in rows])
            y=np.asarray([transform(int(r[target])) for r in rows])
            mean=X.mean(0)
            scale=np.sqrt(np.sum((X-mean)**2,axis=0)/len(X))
            scale[scale<1e-10]=1
            Z=np.column_stack([np.ones(len(X)),(X-mean)/scale])
            penalty=np.eye(1+len(features))[1:]
            design=np.row_stack([Z,penalty])
            fit=np.linalg.lstsq(design,np.r_[y,np.zeros(len(features))],rcond=None)[0]
            slopes=fit[1:]/scale
            proposed=np.r_[fit[0]-np.dot(mean,slopes),slopes]
            frozen=np.array([record["intercept"],*(record["coefficients"][k] for k in features)])
            error=float(np.abs(proposed-frozen).max())
            require(error<1e-9,("ridge fit",target,method,error))
            worst=max(worst,error)
            n+=len(proposed)
    return dict(models=len(rows),coefficients_including_intercepts=n,
                maximum_absolute_error=worst,unique_weights=183,held_weight_overlap=0,seed_overlap=0)


def score(record,info):
    value=record["intercept"]
    for key,coef in record["coefficients"].items():
        value+=transform(info[key])*coef
    require(math.isfinite(value),"nonfinite value")
    if value<0:
        return 0.
    if value>=math.log1p(COUNT):
        return float(COUNT)
    return math.expm1(value)


def probability(w,l):
    # Symmetry of the fair binomial. Counts are exact even at all ties.
    n=w+l
    return Fraction(sum(math.comb(n,j) for j in range(l+1)),1<<n)


def ranks(values):
    ret=[None]*len(values)
    previous=0
    for _,items in groupby(sorted(range(len(values)),key=values.__getitem__),key=values.__getitem__):
        block=list(items)
        for i in block:
            ret[i]=2*previous+1+len(block)
        previous+=len(block)
    return ret


def rho(x,y):
    a,b=ranks(x),ranks(y)
    center=len(x)+1
    dx=sum((v-center)**2 for v in a)
    dy=sum((v-center)**2 for v in b)
    if dx==0 or dy==0:
        return None
    return sum((u-center)*(v-center) for u,v in zip(a,b))/math.sqrt(dx*dy)


def measures(y,hat):
    residuals=[abs(a-b) for a,b in zip(y,hat,strict=True)]
    loss=[(transform(a)-transform(b))**2 for a,b in zip(y,hat,strict=True)]
    return dict(log_mse=st.fmean(loss),mae=st.fmean(residuals),median_abs=st.median(residuals),
                total=math.fsum(hat),spearman=rho(y,hat),
                count_exact_after_round=sum(a==round(b) for a,b in zip(y,hat))),loss


def quantile(sorted_vals,k):
    ix=(len(sorted_vals)-1)*k/1000
    i=math.floor(ix)
    return float(sorted_vals[i]+(sorted_vals[i+1]-sorted_vals[i])*(ix-i))


def counts(x):
    w=sum(t>0 for t in x)
    l=sum(t<0 for t in x)
    return dict(win=w,lose=l,tie=len(x)-w-l,n=len(x))


def compare(y,structural,rival,draws):
    delta=[x-z for x,z in zip(rival,structural,strict=True)]
    bill=counts(delta)
    p=probability(bill["win"],bill["lose"])
    boot=np.sort(np.asarray(delta)[draws].sum(axis=1)/len(y))
    nz=[s for value,s in zip(y,delta) if value!=0]
    zeros=[s for value,s in zip(y,delta) if value==0]
    result=dict(**bill,exact_p=str(p),p=float(p),mean_delta=st.fmean(delta),
                min_nonzero_abs_delta=min((abs(v) for v in delta if v),default=None),
                positive_outcome=dict(**counts(nz),net=math.fsum(nz)),
                zero_outcome=dict(**counts(zeros),net=math.fsum(zeros)),
                interval=[quantile(boot,25),quantile(boot,975)])
    return result,p


def targets(row):
    c=row["values"]
    return dict(split=c["signal_H"]-c["middle_H"],H=c["signal_H"]-c["signal_F4"],
                frontier=c["frontier"]-c["signal_H"],headroom=c["strict"]-c["signal_H"])


def reduction(rows):
    result={}
    times=[r["timing"] for r in rows]
    for key in times[0]:
        t=[r[key] for r in times]
        result[key]=dict(median_s=st.median(t),total_s=math.fsum(t),
             predictor_lower=sum(r["formation"]<r[key] for r in times),
             paired_median_ratio=st.median(r["formation"]/r[key] for r in times))
    return result


def evaluate(records,params):
    n=len(records)
    require(n==96 and [r["seed"] for r in records]==list(range(61001,61097)),"cohort scope")
    random=np.random.Generator(np.random.PCG64(SEED))
    draws=random.integers(0,n,size=(10000,n))
    report={}
    details=[]
    family={}
    for name in TARGETS:
        y=[targets(r)[name] for r in records]
        fitted={method:params["fit"][name][method] for method in (*BASE,"structural")}
        estimates={}
        for method in (*BASE,"structural"):
            estimates[method]=[score(fitted[method],r["forecast"]["support"] if method=="structural"
                                     else r["values"]) for r in records]
        estimates["zero"]=[0.]*n
        estimates["raw_proxy"]=[r["forecast"]["support"][params["predictors"][name][0]]
                                 for r in records]
        require(all(z==r["forecast"]["estimates"][name] for z,r in zip(estimates["structural"],records)),
                ("forecast score",name))
        logs={}
        metrics={}
        for method,vector in estimates.items():
            metrics[method],logs[method]=measures(y,vector)
        tests={}
        intersection=Fraction(0)
        for method in (*BASE,"zero","raw_proxy"):
            tests[method],p=compare(y,logs["structural"],logs[method],draws)
            if method in BASE:
                intersection=max(intersection,p)
        z=estimates["structural"]
        positive=[int(x>0) for x in y]
        # Frozen predictors are continuous counts; the following detection
        # summary uses a post-hoc threshold and is never a success criterion.
        conf=dict(tp=sum(v>=0.5 and a for v,a in zip(z,positive)),
                  fp=sum(v>=0.5 and not a for v,a in zip(z,positive)),
                  tn=sum(v<0.5 and not a for v,a in zip(z,positive)),
                  fn=sum(v<0.5 and a for v,a in zip(z,positive)))
        data=dict(total=sum(y),minimum=min(y),maximum=max(y),nonzero=sum(int(i!=0) for i in y),
                  rare_nonzero=sum(int(i!=0) for i in y)<5,raw_nonzero=sum(z!=0 for z in estimates["raw_proxy"]),
                  metrics=metrics,paired=tests,posthoc_confusion=conf,
                  raw_exact=sum(a==b for a,b in zip(y,estimates["raw_proxy"])))
        if name!="headroom":
            data.update(intersection_p=float(intersection),intersection_exact=str(intersection))
            family[name]=intersection
        for i,a in enumerate(records):
            details.append(dict(seed=a["seed"],target=name,truth=y[i],**{k:u[i] for k,u in estimates.items()}))
        report[name]=data
    ordered=sorted(family,key=family.get)
    adjusted=Fraction(0)
    for i,key in enumerate(ordered):
        adjusted=min(Fraction(1),max(adjusted,(len(ordered)-i)*family[key]))
        data=report[key]
        mean_ok=all(data["paired"][m]["mean_delta"]>0 for m in (*BASE,"zero"))
        data.update(holm_exact=str(adjusted),holm_p=float(adjusted),mean_ok=mean_ok,
                    clears_rule=bool(adjusted<=Fraction(1,20) and mean_ok and len(records)>=32))
    replay={}
    for key in ("boxes_total","active_groups","active_directions","active_unique_atoms",
                "explicit_direction_atoms","mixed_primary","threshold_ambiguous"):
        q=[r["work"].get(key,0) for r in records]
        replay[key]=dict(total=sum(q),minimum=min(q),maximum=max(q),median=st.median(q))
    return dict(models=n,bootstrap=dict(seed=SEED,draws=10000,sha256=sha256(draws.tobytes()).hexdigest()),
             targets=report,timing=reduction(records),operations_in_independent_replay=replay,
             frontier_differs_headroom=[(r["seed"],targets(r)["frontier"],targets(r)["headroom"])
                                      for r in records if targets(r)["frontier"]!=targets(r)["headroom"]]),details


def run():
    raw=(HERE/"observations.json").read_bytes()
    original=json.loads(raw)
    records=original["models"]
    _,links=audit.metadata()
    require(all(original["links"][k]==v for k,v in links.items()),"changed freeze inputs")
    params=json.loads(audit.bound(audit.HIST/"params.json",audit.PARAMS))
    training=list(csv.DictReader(StringIO(audit.bound(audit.HIST/"results/training.csv",
                               links["p7_checked"]["results/training.csv"]).decode("utf-8-sig"))))
    fits=old_fit(params,training,records)
    report,rows=evaluate(records,params)
    out=StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data=out.getvalue().encode("utf8")
    report.update(fit=fits,observations_sha256=sha256(raw).hexdigest(),details_sha256=sha256(data).hexdigest(),
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    return json.loads(wire(report)),data


if __name__=="__main__":
    psutil.Process().cpu_affinity([18])
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result,table=run()
    doc=HERE/"statistics.json"
    csvfile=HERE/"predictions.csv"
    if args.write:
        with doc.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
        with csvfile.open("xb") as s:
            s.write(table)
    require(json.loads(doc.read_bytes())==result and csvfile.read_bytes()==table,"statistical drift")
    print(result["fit"])
    for key,x in result["targets"].items():
        print(key,x["nonzero"],x.get("holm_p"),x.get("clears_rule"),x["raw_exact"],x["posthoc_confusion"])
