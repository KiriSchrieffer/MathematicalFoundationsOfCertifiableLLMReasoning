"""Reproduce the locally frozen weight-only regressors from historical data."""
from hashlib import sha256
from pathlib import Path
import json
from .fit import historical,matrix,train,transform
from .archive import HERE,RESULTS,wire,require,sha
from .model import VERSION,TARGETS,PREDICTORS,COMPARATORS,engineered,digest

LOCK=("__init__.py","model.py","statistics.py","features.py","params.json","PROTOCOL.md",
      "freeze.py","fit.py","extract.py","archive.py","results/features.csv",
      "results/strata.csv","results/training.csv","../results/historical_v2/design.json",
      "../../phase3e/release.json","../../phase3d2/freeze.json")


def store(path,payload):
    if not path.exists():
        with path.open("xb") as stream:stream.write(payload)
    require(path.read_bytes()==payload,"frozen version changed "+path.name)


def fit(rows):
    params={}
    for target in TARGETS:
        table={}
        Y=transform([[r["y"][target]] for r in rows])
        for k,fields in dict(**COMPARATORS,structural=PREDICTORS[target]).items():
            X=matrix(rows,fields)
            intercept,coef=train(X,Y)
            table[k]=dict(intercept=float(intercept[0]),coefficients=dict(zip(fields,coef[:,0].tolist(),strict=True)))
        params[target]=table
    return dict(version=VERSION,size=len(rows),predictors=PREDICTORS,comparators=COMPARATORS,fit=params)


def main():
    from .archive import save_csv
    data=historical()
    names=set(k for v in (*PREDICTORS.values(),*COMPARATORS.values()) for k in v)
    for r in data:r["x"]=engineered(r["x"])
    save_csv(RESULTS/"training.csv",[dict(cohort=r["cohort"],seed=r["seed"],weights=r["weights"],
             audit=r["audit"],**r["y"],**{k:r["x"][k] for k in sorted(names)}) for r in data])
    params=fit(data)
    store(HERE/"params.json",wire(params))
    lock=dict(version=VERSION,parameters=digest(params),
              sha256={name:sha((HERE/name).read_bytes()) for name in LOCK})
    require(lock["sha256"]["params.json"]==digest(params),"parameter digest")
    store(HERE/"freeze.json",wire(lock))
    print("parameters",digest(params),"freeze",digest(lock))


if __name__=="__main__":main()
