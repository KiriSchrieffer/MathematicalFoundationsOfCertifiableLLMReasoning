"""Retrospective scoring only. No training, threshold selection or feature selection."""
import math
import numpy as np
from .model import VERSION,D,TARGETS,COMPARATORS,score,digest

PRIMARY=TARGETS[:3]
BOOT=10000
SEED=2026122207


def signed(x):
    a=np.asarray(x,dtype=float)
    return np.sign(a)*np.log1p(abs(a))


def sign_p(wins,losses):
    n=wins+losses
    return sum(math.comb(n,j) for j in range(wins,n+1))/(1<<n)


def holm(p):
    order=sorted(p,key=p.get)
    highest=0.
    ans={}
    for i,k in enumerate(order):
        highest=max(highest,min(1.,(len(order)-i)*p[k]))
        ans[k]=highest
    return ans


def ranks(x):
    _,inv,sizes=np.unique(x,return_inverse=True,return_counts=True)
    return np.asarray((np.cumsum(sizes)-0.5*sizes)[inv],dtype=float)


def metrics(truth,estimate):
    y=np.asarray(truth,dtype=float)
    z=np.asarray(estimate,dtype=float)
    if not np.isfinite(z).all():raise ValueError("nonfinite estimates")
    u,v=ranks(y),ranks(z)
    rho=None if np.ptp(u)==0 or np.ptp(v)==0 else float(np.corrcoef(u,v)[0,1])
    return dict(n=len(y),nonzero=int(np.count_nonzero(y)),signed_log_mse=float(np.mean((signed(y)-signed(z))**2)),
                mae=float(np.mean(abs(y-z))),total=float(y.sum()),predicted_total=float(z.sum()),
                spearman=rho)


def paired(y,z,w,draws):
    # Positive differences favor the weight-only predictor.
    delta=(signed(y)-signed(w))**2-(signed(y)-signed(z))**2
    wins,losses=int((delta>0).sum()),int((delta<0).sum())
    boot=delta[draws].mean(axis=1)
    return dict(mean_reduction=float(delta.mean()),
                interval95=np.quantile(boot,[.025,.975]).tolist(),
                wins=wins,losses=losses,ties=len(y)-wins-losses,
                p_sign=sign_p(wins,losses))


def labels(r):
    keys=("strict","signal_H","signal_F4","middle_H","frontier","prior","low")
    if not all(type(r[k]) is int and 0<=r[k]<=D for k in keys):
        raise ValueError("invalid outcome counts")
    if not (r["prior"]<=r["signal_F4"]<=r["signal_H"]<=r["strict"]
            and r["prior"]<=r["middle_H"]<=r["strict"]
            and r["prior"]<=r["frontier"]<=r["strict"] and r["low"]<=r["strict"]):
        raise ValueError("invalid coverage nesting")
    return (dict(split=r["signal_H"]-r["middle_H"],H=r["signal_H"]-r["signal_F4"],
                 frontier=r["frontier"]-r["signal_H"],headroom=r["strict"]-r["signal_H"]),
            dict(failed=D-r["strict"],low=r["low"],residual=D-r["prior"]))


def extract(records,params):
    out=[]
    expected=digest(params)
    weights=set()
    for r in records:
        p=r["prediction"]
        key=p["weights"]
        if (type(key) is not str or len(key)!=64 or any(c not in "0123456789abcdef" for c in key)
                or key in weights or r.get("weight_sha256",key)!=key):
            raise ValueError("duplicate or mismatched weight digest")
        weights.add(key)
        if p["version"]!=VERSION or p["parameters"]!=expected:
            raise ValueError("wrong forecast version")
        truth,x=labels(r)
        prediction={}
        for t in TARGETS:
            table=params["fit"][t]
            estimate=p["estimates"][t]
            if (type(estimate) not in (float,int) or not 0<=estimate<=D or
                    estimate!=score(p["support"],table["structural"])):
                raise ValueError("invalid structural estimate")
            prediction[t]={key:score(x,table[key]) for key in COMPARATORS}
            prediction[t].update(structural=estimate,zero=0.)
        out.append(dict(weights=key,y=truth,prediction=prediction))
    return out


def evaluate_records(records,params):
    if not records:raise ValueError("missing predictions")
    parsed=extract(records,params)
    n=len(parsed)
    draws=np.random.Generator(np.random.PCG64(SEED)).integers(n,size=(BOOT,n))
    result={}
    p={}
    for t in TARGETS:
        y=np.array([r["y"][t] for r in parsed])
        z={m:np.array([r["prediction"][t][m] for r in parsed])
             for m in (*COMPARATORS,"structural","zero")}
        summary={m:metrics(y,a) for m,a in z.items()}
        pairs={m:paired(y,z["structural"],z[m],draws) for m in (*COMPARATORS,"zero")}
        result[t]=dict(metrics=summary,paired=pairs,rare_nonzero=int(np.count_nonzero(y))<5)
        if t in PRIMARY:
            p[t]=max(pairs[m]["p_sign"] for m in COMPARATORS)
    adjusted=holm(p)
    for t in PRIMARY:
        a=result[t]
        a.update(intersection_p=p[t],holm_p=adjusted[t],
                 clears_rule=bool(n>=32 and adjusted[t]<=.05 and
                    all(b["mean_reduction"]>0 for b in a["paired"].values())))
    return dict(version=VERSION,n=n,parameters=digest(params),targets=result,matched=parsed,
                minimum_cohort_met=n>=32,draws=BOOT,seed=SEED)
