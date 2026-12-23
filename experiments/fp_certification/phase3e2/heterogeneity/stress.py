"""Retrospective opportunity accounting and post-selection oracle stress tests."""
from collections import Counter
from fractions import Fraction as F
import numpy as np
from .analysis import cases,read,persist,split_rows,reverse,transform,train,cv_linear,matrix,metrics
from .model import TARGETS,PREDICTORS,COMPARATORS
from .archive import require


def margins(data):
    rows=read("low_margins.csv")
    indexes={(r["cohort"],r["seed"]):r for r in data}
    for row in data:
        row["x"].update(exact_30_to_500=0,exact_tiny=0,low_strict_last=0)
    bands={}
    for x in rows:
        r=indexes[x["cohort"],int(x["seed"])]
        gap=F(x["margin"])*10**6
        pred=30<gap<=500
        r["x"]["exact_30_to_500"]+=int(pred)
        r["x"]["exact_tiny"]+=int(gap<=30)
        r["x"]["low_strict_last"]+=int(x["strict_last"])
        h,f,m=(int(x[k]) for k in ("signal_H","signal_F4","middle_H"))
        if h>f:require(pred,"wrong numerical band")
        if gap<=30:require(not h,"very low margin received proof")
        cohort="previous32" if r["cohort"]=="prospective" else (
            "dev" if r["seed"] in {123,1951,17194} else "official148")
        level=x["band_upper_micro"]
        c=bands.setdefault(cohort,{}).setdefault(level,Counter())
        c.update(dict(total=1,H=h-f,remaining=1-h,split=h-m))
    return bands


def account(data):
    answer={}
    for group,mask in split_rows(data).items():
        subset=[r for r,k in zip(data,mask,strict=True) if k]
        result={}
        for t in TARGETS[:3]:
            gain=[r["y"][t] for r in subset]
            available=[r["y"]["headroom"]+r["y"][t] if t!="frontier" else r["y"]["headroom"]
                       for r in subset]
            nonzero=[g/x for g,x in zip(gain,available,strict=True) if x]
            result[t]=dict(n=len(subset),gain=sum(gain),mean_gain=sum(gain)/len(gain),
                    available=sum(available),mean_available=sum(available)/len(subset),
                    zero_available=available.count(0),maximum_available=max(available),
                    macro_efficiency=sum(nonzero)/len(nonzero),
                    input_efficiency=sum(gain)/sum(available))
        answer[group]=result
    shifts={}
    for comparator in ("previous32","official148"):
        d=shifts[comparator]={}
        for t in TARGETS[:3]:
            dev,control=answer["dev"][t],answer[comparator][t]
            a,b=dev["mean_available"],control["mean_available"]
            c,e=dev["input_efficiency"],control["input_efficiency"]
            d[t]=dict(gain=dev["mean_gain"]-control["mean_gain"],
                      available=(a-b)*(c+e)/2,conversion=(a+b)*(c-e)/2)
    return dict(cohorts=answer,shifts=shifts)


def comparison(data):
    Y=transform([[r["y"][t] for t in TARGETS[:3]] for r in data])
    panel=split_rows(data)
    out={}
    for j,t in enumerate(TARGETS[:3]):
        out[t]={}
        z=Y[:,j:j+1]
        config={**COMPARATORS,"structural":PREDICTORS[t],"true_margin_band":["exact_30_to_500"],
                "true_low_histogram":["exact_tiny","exact_30_to_500","low","low_strict_last"],
                "strong_truth_baseline":["failed","residual","exact_30_to_500","exact_tiny","low","low_strict_last"]}
        for name,inputs in config.items():
            X=matrix(data,inputs)
            d=out[t][name]={}
            pred=reverse(cv_linear(X,z,np.eye(len(z),dtype=bool)))[:,0]
            truth=reverse(z[:,0])
            d["loo183"]=metrics(truth,pred)
            for arg,mask in (("dev3_to_old32",panel["dev"]),("official151_to_old32",~panel["previous32"])):
                b,w=train(X[mask],z[mask])
                take=panel["previous32"]
                d[arg]=metrics(truth[take],reverse(np.maximum(0,X[take]@w+b))[:,0])
    return out


if __name__=="__main__":
    data=cases()
    bands=margins(data)
    persist("stress.json",dict(margins=bands,opportunity=account(data),historical_only=comparison(data)))
