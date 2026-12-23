"""Model-level exploratory fitting. Restricted inputs at inference live in model.py."""
from pathlib import Path
import csv
from hashlib import sha256
import json
import math
import numpy as np
from .archive import HERE,RESULTS,rows,save_csv,require,wire


D=64**4
TARGETS=("split","H","frontier","headroom")
BASE=("constant","accuracy","margin","prior","joint")
DEV={123,17194,1951}


def historical(source=True):
    old=rows()
    indexed={(r["cohort"],int(r["seed"])):r for r in old}
    records=[]
    def load_table(filename):
        with (RESULTS/filename).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    fields,geometry=load_table("features.csv"),load_table("strata.csv")
    for f,g in zip(fields,geometry,strict=True):
        key=f["cohort"],int(f["seed"])
        panel,s=key
        r=indexed.pop(key)
        require(f["weights"]==g["weights"]==r["weight_sha256"],"heterogeneity linkage")
        x={k:float(v) for k,v in f.items() if k not in ("cohort","seed","weights")}
        x.update({k:float(r[k]) for k in ("failed","low","residual","roots","original_groups")})
        x.update({k:float(g[k]) for k in ("strict_last_mass","both_axes","strict_last_roots")})
        y=dict(split=int(r["diff_split"]),H=int(r["diff_H"]),headroom=int(r["remaining"]))
        audit=""
        if source:
            folder=HERE.parent/"results"/"historical_v2"/panel/str(s)
            check=json.loads((folder/"resource.json").read_bytes())
            raw=(folder/"audit.json").read_bytes()
            audit=sha256(raw).hexdigest()
            require(check["status"]=="passed" and check["digest"]==audit,"old frontier audit")
            d=json.loads(raw)
            z=d["check"]
            require((d["cohort"],d["seed"])==key and z["strict"]==int(r["strict"])
                    and z["false_accept"]==z["false_reject"]==0,"matched frontier cohort")
            require(d["methods"]["frontier"]["header"]["weights"]==r["weight_sha256"],
                    "frontier weights")
            y["frontier"]=int(z["acceptable"])-int(r["signal_H"])
        records.append(dict(cohort=panel,seed=s,weights=f["weights"],x=x,y=y,audit=audit))
    require(not indexed,"incomplete historical linkage")
    return records


def transform(x):
    a=np.asarray(x,dtype=np.float64)
    return np.sign(a)*np.log1p(abs(a))


def reverse(x):
    a=np.asarray(x,dtype=np.float64)
    return np.sign(a)*np.expm1(abs(a).clip(0,math.log1p(D)))


def matrix(records,keys):
    return transform([[r["x"][k] for k in keys] for r in records])


def train(X,Y,ridge=1.0):
    center=X.mean(axis=0)
    spread=X.std(axis=0)
    spread[spread<1e-10]=1
    Z=(X-center)/spread
    level=Y.mean(axis=0)
    A=Z.T@Z+ridge*np.eye(Z.shape[1])
    coef=np.linalg.solve(A,Z.T@(Y-level)) if Z.shape[1] else np.zeros((0,Y.shape[1]))
    return (level-(center/spread)@coef),coef/spread[:,None]


def configurations(f):
    common=dict(constant=[],accuracy=["failed"],margin=["low"],prior=["residual"],
                joint=["failed","low","residual"],early=["residual","roots","original_groups"],
                prior_geometry=["residual","strict_last_mass","strict_last_roots","both_axes"],
                scale=[k for k in f if k.startswith("scale_")],
                attention=[k for k in f if k.startswith(("att_","copy_"))],
                direction=["proxy_fail","proxy_low","proxy_narrow","proxy_tiny"],
                profile=["proxy_row_fail","proxy_row_low","proxy_row_narrow","proxy_row_tiny"],
                geometry=["proxy_primary_opportunity","proxy_primary_signal","proxy_primary_coarse"],
                unpooled=["proxy_opportunity","proxy_signal","proxy_coarse"],
                full=["proxy_row_fail","proxy_row_low","proxy_row_narrow","proxy_row_tiny",
                      "proxy_primary_opportunity","proxy_primary_signal","proxy_primary_coarse"])
    for k in f:
        if k.startswith("proxy_"):
            common[k]=[k]
    return common


def split_rows(rows):
    off=np.array([r["cohort"]=="official" for r in rows])
    dev=np.array([r["seed"] in DEV for r in rows])
    return {"all":np.ones(len(rows),bool),"official148":off&~dev,"dev":dev,"previous32":~off}


def cv_linear(X,Y,fold,ridge=1.):
    """All normalization and response scaling are fitted inside the outer fold."""
    output=np.empty_like(Y)
    for validation in fold:
        held=np.asarray(validation)
        b,w=train(X[~held],Y[~held],ridge)
        output[held]=b+X[held]@w
    return np.maximum(0,output)


def folds(rows):
    panel=split_rows(rows)
    return {"loo":np.eye(len(rows),dtype=bool),
            "queue":[panel["previous32"],~panel["previous32"]],
            "dev_transfer":[panel["dev"],~panel["dev"]]}


def exploratory(records,detailed=False):
    config=configurations(records[0]["x"])
    panel=split_rows(records)
    targets=[t for t in TARGETS if t in records[0]["y"]]
    Y=transform([[i["y"][t] for t in targets] for i in records])
    fields=folds(records)
    rv={}
    for name,features in config.items():
        X=matrix(records,features)
        rg=12.0 if len(features)>3 else 1.0
        for method in ("loo","queue","dev_transfer"):
            pred=cv_linear(X,Y,fields[method],rg)
            rv[method,name]=pred
    for ci,t in enumerate(targets):
        for method,group in (("loo","all"),("queue","previous32"),("queue","official148"),("dev_transfer","dev")):
            scores={}
            mask=panel[group]
            y=Y[mask,ci]
            for name in config:
                yp=rv[method,name][mask,ci]
                scores[name]=(float(np.mean((y-yp)**2)),float(np.mean(abs(reverse(y)-reverse(yp)))))
            print(t,method,group,[(k,round(scores[k][0],3),round(scores[k][1],2)) for k in
                 list(BASE)+["prior_geometry","scale","attention","direction","profile","geometry","full"]+
                 sorted(scores,key=scores.get)[:4]])
    return rv


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    exploratory(historical(not args.partial))
