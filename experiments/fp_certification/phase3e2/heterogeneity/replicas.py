"""Secondary distribution check on the older, matched-name R3 archive.

No new training, F0 evaluation, forecast fitting or use of R3 performance.
"""
import csv,json
from time import perf_counter
from .archive import HERE,RESULTS,require,save_csv,sha,wire
from .features import features
from .model import engineered
from ...phase3d2.fresh import external

GROSS=HERE.parents[2]/"gross_reproduction"


def archive():
    raw=(GROSS/"SHA256.json").read_bytes()
    require(sha(raw)=="c65636e650ee33519ff924c54dd80485dbe6d83f07af6f967b1b339d2fd15358","R3 manifest")
    index=json.loads(raw)
    models={}
    for name in ("models/train-4-64.json","models/replica-4-64.json"):
        raw=(GROSS/name).read_bytes()
        require(sha(raw)==index[name],"R3 submanifest")
        for s,row in json.loads(raw)["models"].items():
            require(int(s)==row["seed"] and int(s) not in models,"R3 repeated seed")
            models[int(s)]=row
    with (RESULTS/"features.csv").open() as f:
        old=list(csv.DictReader(f))
    used={r["weights"] for r in old}
    target={int(r["seed"]) for r in old if r["cohort"]=="official"}
    require(len(target)==151 and set(models)-target=={124,125},"R3 extras")
    for seed in sorted(target):
        row=models[seed]
        path=GROSS/row["file"]
        require(path.parent==GROSS/"models" and sha(path.read_bytes())==row["sha256"],"R3 input")
        w=external(path)
        key=sha(wire(w))
        require(key not in used,"model repeated across archives")
        used.add(key)
        yield seed,key,w


if __name__=="__main__":
    tick=perf_counter()
    data=[]
    for i,(s,key,w) in enumerate(archive()):
        f=engineered(features(w))
        data.append(dict(seed=s,weights=key,**f))
        if not i%20:print(i,round(perf_counter()-tick,2),flush=True)
    print(save_csv(RESULTS/"replicas.csv",data))
