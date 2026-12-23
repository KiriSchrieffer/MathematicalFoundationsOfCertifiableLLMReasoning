"""Compute exploratory predictors without passing any identifiers to features()."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from time import perf_counter
import json
from .archive import rows,save_csv,RESULTS,sha,wire,require
from .features import features
from ...phase3c.checker import load_official
from ...phase3d2.fresh import external
from ..diagnostics.frozen import RELEASE,archive_index,load


def weights(r):
    panel=r["cohort"]
    seed=int(r["seed"])
    if panel=="official":
        w=load_official(seed)
    else:
        require(panel=="prospective","cohort")
        name=f"results/{panel}/{seed}/model.npz"
        load(name,archive_index())
        w=external(RELEASE/name)
    require(sha(wire(w))==r["weight_sha256"],"model binding")
    return w


def run():
    data=[]
    seconds=[]
    for i,r in enumerate(rows()):
        w=weights(r)
        t=perf_counter()
        f=features(w)
        duration=perf_counter()-t
        data.append(dict(cohort=r["cohort"],seed=int(r["seed"]),weights=r["weight_sha256"],**f))
        seconds.append(duration)
        if i%10==0:print(i,round(sum(seconds),2),round(max(seconds),3),flush=True)
    digest=save_csv(RESULTS/"features.csv",data)
    print("features",digest)
    archive=RESULTS/"speed.json"
    if not archive.exists():
        with archive.open("xb") as stream:
            stream.write(wire(dict(features=digest,seconds=seconds)))


if __name__=="__main__":run()
