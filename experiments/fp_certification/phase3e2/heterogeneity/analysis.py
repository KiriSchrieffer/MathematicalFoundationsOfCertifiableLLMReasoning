"""Historical ablations and selection checks. Never run on the prospective cohort."""
from collections import defaultdict
from itertools import combinations
from math import comb
import csv
import json
import numpy as np
from .archive import RESULTS,require,save_csv,sha,wire
from .fit import historical,configurations,transform,reverse,matrix,train,cv_linear,split_rows,DEV
from .model import engineered,TARGETS,PREDICTORS,COMPARATORS
from .statistics import metrics,sign_p
from .replay import locked


def read(name):
    with (RESULTS/name).open(encoding="utf8") as f:return list(csv.DictReader(f))


def persist(name,doc):
    data=wire(doc)
    path=RESULTS/name
    if path.exists():require(path.read_bytes()==data,"changed secondary result "+name)
    else:
        with path.open("xb") as stream:stream.write(data)
    print(name,sha(data))


def cases():
    data=historical()
    for r,part,mix in zip(data,read("localize.csv"),read("strata.csv"),strict=True):
        require(part["weights"]==mix["weights"]==r["weights"],"audit key")
        f=engineered(r["x"])
        for k in ("initial_H_unknown","last_H_unknown","negative_bound","positive_bound","both_long"):
            f[k]=int(part[k])
        for k in ("fine","tiny","micro"):
            f["cut_"+k]=max(0,f["proxy_row_narrow"]-f["proxy_row_"+k])
            f["sum_"+k]=f["proxy_primary_signal"]+f["proxy_row_"+k]
        f["out_only"]=f["proxy_row_recoverable"]-f["proxy_row_last_recoverable"]
        r["x"]=f
        r["diagnostic"]={k:int(mix[k]) for k in ("signal_mixed_positives","signal_pure_true_positives",
                "middle_mixed_positives","middle_pure_true_positives","diff_H_last","diff_H_other")}
    return data


def plans(rows):
    n=len(rows)
    parts=split_rows(rows)
    all_cases=np.ones(n,dtype=bool)
    observed=parts["official148"]
    previous=parts["previous32"]
    dev=parts["dev"]
    return [("loo",np.eye(n,dtype=bool),dict(all183=all_cases,official148=observed,previous32=previous,dev3=dev)),
            ("transfer",[previous,~previous],dict(previous32=previous,official148=observed,official151=~previous)),
            ("exclude_dev",[dev,~dev],dict(dev3=dev)),
            ("same_train148",[~observed,observed],dict(dev3=dev,previous32=previous))]


def ablations(rows):
    config=configurations(rows[0]["x"])
    config.update(depth=["positive_bound","negative_bound"],early_H=["initial_H_unknown","last_H_unknown"],
            depth_only=["positive_bound"],depth_paired=["positive_bound","both_long"],
            out_only=["out_only"],micro_and_split=["proxy_primary_signal","proxy_row_micro"],
            micro_added=["proxy_primary_signal","proxy_row_micro","proxy_row_last_narrow"],
            tiny_added=["proxy_primary_signal","proxy_row_tiny","proxy_primary_mixed"],
            broad=["proxy_primary_signal","proxy_row_tiny","proxy_primary_opportunity","proxy_row_narrow"])
    for band in ("fine","tiny","micro"):
        config["numeric_"+band]=["cut_"+band]
        config["numeric_last_"+band]=["cut_"+band,"proxy_row_last_narrow"]
        config["numeric_local_"+band]=["cut_"+band,"proxy_row_last_recoverable"]
        config["new_"+band]=["sum_"+band]
    matrices={n:matrix(rows,c) for n,c in config.items()}
    response=np.array([[r["y"][k] for k in TARGETS] for r in rows])
    truth=transform(response)
    scores=[]
    forecasts=[]
    for scheme,fold,populations in plans(rows):
        predictions={}
        for name,x in matrices.items():
            ridge=12. if x.shape[1]>3 else 1.
            predictions[name]=reverse(cv_linear(x,truth,fold,ridge))
        answers=np.zeros_like(truth)
        for ci,t in enumerate(TARGETS):
            X=matrix(rows,PREDICTORS[t])
            answers[:,ci]=reverse(cv_linear(X,truth[:,ci:ci+1],fold))[:,0]
        predictions["structural"]=answers
        predictions["zero"]=np.zeros_like(response)
        predictions["raw"]=np.array([[r["x"][PREDICTORS[t][0]] for t in TARGETS] for r in rows])
        for group,idx in populations.items():
            for ci,t in enumerate(TARGETS):
                for name,z in predictions.items():
                    y=response[idx,ci]
                    pred=z[idx,ci]
                    out=metrics(y,pred)
                    scores.append(dict(fit=scheme,validation=group,target=t,method=name,**out))
        for j,r in enumerate(rows):
            if not any(mask[j] for mask in populations.values()):continue
            for ci,t in enumerate(TARGETS):
                cols={k:float(predictions[k][j,ci]) for k in ("structural","raw","early","prior_geometry",
                      "depth","scale","attention","profile","direction","geometry","unpooled","full",*COMPARATORS)}
                forecasts.append(dict(cohort=r["cohort"],seed=r["seed"],fit=scheme,target=t,actual=int(response[j,ci]),**cols))
    for name,table in (("ablations.csv",scores),("predictions.csv",forecasts)):
        print(name,save_csv(RESULTS/name,table))
    return forecasts


def nested(rows):
    # Exploratory sensitivity only. Candidate construction itself drew on the old population.
    y=transform([[r["y"][k] for k in TARGETS] for r in rows])
    n=len(rows)
    panel=split_rows(rows)
    out={}
    for h,t in enumerate(TARGETS[:3]):
        variants={
            "split":[["proxy_primary_opportunity"],["proxy_primary_middle"],["proxy_opportunity"],
                     ["proxy_primary_signal","proxy_primary_opportunity","proxy_primary_coarse"]],
            "H":[[f"cut_{k}"]+extra for k in ("fine","tiny","micro") for extra in ([],["proxy_row_last_narrow"])],
            "frontier":[u for k in ("fine","tiny","micro") for u in
                 ([f"sum_{k}"],["proxy_primary_signal",f"proxy_row_{k}"])]}[t]
        mat=[matrix(rows,v) for v in variants]
        selection=[0]*len(mat)
        forecasts=[]
        for j in range(n):
            use=np.arange(n)!=j
            val_rows=np.flatnonzero(use)
            folds=[np.arange(n-1)%5==k for k in range(5)]
            loss=[np.mean((y[use,h:h+1]-cv_linear(x[use],y[use,h:h+1],folds))**2) for x in mat]
            winner=int(np.argmin(loss))
            selection[winner]+=1
            b,w=train(mat[winner][use],y[use,h:h+1])
            forecasts.append(float(reverse(max(0.,float((b+mat[winner][j]@w)[0])))))
        out[t]=dict(candidates=variants,choices=selection,metrics=metrics(reverse(y[:,h]),forecasts))
    return out


def selection(rows,forecasts):
    off=[r for r in rows if r["cohort"]=="official"]
    require(len(off)==151,"official controls")
    def columns(r):
        return {**r["y"],**{k:r["x"][k] for k in ("failed","low","residual","proxy_primary_opportunity",
            "numeric_gap","residual_gap","positive_bound","proxy_primary_signal","strict_last_mass")}}
    names=list(columns(off[0]))
    universe=np.asarray([list(columns(r).values()) for r in off],int)
    idx=np.array([r["seed"] in DEV for r in off])
    sums=universe[idx].sum(0)
    triplets=np.array(list(combinations(range(len(off)),3)),dtype=np.int16)
    require(len(triplets)==comb(151,3),"triple count")
    at_least=sum(universe[triplets[:,i]] for i in range(3))>=sums
    counts=dict(zip(names,at_least.sum(0).tolist(),strict=True))
    joint=np.all(at_least[:,[names.index(t) for t in TARGETS[:3]]],axis=1).sum()
    ranks={}
    for j,r in enumerate(off):
        if idx[j]:
            comparison=(universe>universe[j]).sum(0)+1
            ranks[str(r["seed"])]=dict(zip(names,comparison.tolist(),strict=True))
    group=split_rows(rows)
    totals={}
    for label in ("dev","previous32","official148"):
        subset=[r for r,b in zip(rows,group[label],strict=True) if b]
        values={k:sum(columns(r)[k] for r in subset) for k in names}
        values.update({k:sum(r["diagnostic"][k] for r in subset) for k in subset[0]["diagnostic"]})
        totals[label]=dict(n=len(subset),sums=values)
    gap={}
    for k in TARGETS[:3]:
        split=[s for s in forecasts if s["fit"]=="same_train148" and s["target"]==k]
        trained=[s for s in split if s["cohort"]=="prospective"]
        dev=[s for s in split if s["cohort"]=="official"]
        require((len(dev),len(trained))==(3,32),"fixed comparison")
        avg=lambda a,col:sum(s[col] for s in a)/len(a)
        diffs={col:avg(dev,col)-avg(trained,col)
               for col in ("actual","raw","structural","joint","prior","margin","accuracy","prior_geometry","depth")}
        gap[k]=dict(mean_differences=diffs,unexplained=diffs["actual"]-diffs["structural"],
                    predicted_ratio=diffs["structural"]/diffs["actual"])
    return dict(unordered_triples=len(triplets),threshold=dict(zip(names,sums.tolist(),strict=True)),
                at_least=counts,joint=int(joint),descending_ranks=ranks,populations=totals,
                common_fit_gap=gap)


def distribution(rows):
    replicas=read("replicas.csv")
    official=[r for r in rows if r["cohort"]=="official"]
    old32=[r for r in rows if r["cohort"]=="prospective"]
    require([int(r["seed"]) for r in replicas]==[r["seed"] for r in official],"paired names")
    out={}
    for field in ("proxy_primary_opportunity","numeric_gap","residual_gap","proxy_primary_signal",
                  "proxy_row_fail","proxy_row_low","att_tail","att_nearest","scale_readout","scale_abs_vou","copy_tail"):
        arrays={k:np.array([r["x"][field] for r in group],float) for k,group in
                (("official",official),("former32",old32))}
        arrays["replicas"]=np.array([float(r[field]) for r in replicas])
        x,y=arrays["official"],arrays["replicas"]
        out[field]=dict(by_cohort={k:dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
            q90=float(np.quantile(x,.90)),maximum=float(np.max(x)),zeros=int((x==0).sum()))
            for k,x in arrays.items()},replica_minus_official=dict(
            median=float(np.median(y-x)),wins=int((y>x).sum()),ties=int((x==y).sum()),
            pairs=int(len(y)),rho=metrics(x,y)["spearman"]),
            development={str(r["seed"]):[float(x[j]),float(y[j])] for j,r in enumerate(official)
                         if r["seed"] in DEV})
    return out


def power():
    out={}
    for n in (32,64,96,128):
        k=next(k for k in range(n+1) if sign_p(k,n-k)<=.05/3)
        def tail(a,p):
            return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(a,n+1))
        out[str(n)]=dict(wins=k,no_tie_power={str(p):tail(k,p) for p in (.6,.65,.7,.75,.8)},
                         five_if_old_rate=tail(5,3/32))
    return out


def run():
    locked()
    data=cases()
    yhat=ablations(data)
    persist("selection.json",selection(data,yhat))
    persist("distributions.json",distribution(data))
    persist("nested.json",nested(data))
    persist("power.json",power())
    locked()


if __name__=="__main__":run()
