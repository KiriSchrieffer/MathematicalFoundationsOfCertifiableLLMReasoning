"""Post-seal independent integer diagnostics and complete vocabulary transfer.

Historical arrays never enter the timing program. Failures with all tokens
below 48 are recomputed at each relevant vocabulary size on the integer graph.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from time import perf_counter

import numpy as np
import psutil

from ...phase3c import arithmetic as fp
from ..exhaustive import engine as fixed
from ..exhaustive.calibration import write
from ..pipeline import require,wire
from . import model,run

OUT=run.OUT
OLD=model.ROOT.parent/"phase3e"
ARCHIVE="6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac"
INTEGER=OUT/"integer"


def bound(path,expected):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==expected,"digest mismatch "+str(path))
    return raw


def post_inputs(job):
    rep=OUT/job["task"]
    ok=json.loads(bound(rep/"checked.json",job["sha256"]))
    measurement=json.loads(bound(rep/"measured.json",ok["measure"]))
    before=json.loads(bound(rep/"seal.json",ok["seal"]))
    measured=measurement["measured"]
    require(ok["ids_equal"] and before["packet"]["identity"]==measured["identity"] and
            measured["header"]==before["packet"]["header"] and ok["certificate"]==ok["primary"] and
            run.digest(rep/"timed.gz")==run.digest(rep/"sealed.gz")==ok["primary"],"wire evidence")
    ids=np.load(BytesIO(bound(rep/"failed.npy",measurement["ids_file"])),allow_pickle=False)
    require(ids.dtype==np.uint32 and ids.ndim==1 and sha256(ids).hexdigest()==before["ids"]==
            measurement["oracle"]["raw_ids"] and np.all(ids[1:]>ids[:-1]),"ID archive")
    return ok,measurement,before,ids


def old_failure(seed):
    manifest=json.loads(bound(OLD/"release.json",ARCHIVE))
    key=f"results/official/{seed}/fail.npy"
    data=np.load(BytesIO(bound(OLD/key,manifest["sha256"][key])),allow_pickle=False)
    require(data.dtype==np.uint32 and data.ndim==1 and np.all(data[1:]>data[:-1]),"old IDs")
    return data


def decode(n,v):
    return (n//v**3,n//v**2%v,n//v%v,n%v)


def encode(x,v):
    a,b,c,d=x
    return ((a*v+b)*v+c)*v+d


def observed(w,front,x,U):
    # Freeze the integer front only. Execute every remaining multiply, add,
    # division and correctly rounded exponential using the original order.
    residual,scores,values=front
    q=x[-1]
    s=[scores[q][i][t] for i,t in enumerate(x)]
    largest=max(s)
    terms=[fp.exp_neg(fp.rn(t-largest)) for t in s]
    den=0
    for h in terms:
        den=fp.rn(den+h)
    p=[fp.rn(h*fp.ONE,den) for h in terms]
    z=fp.linear(p,[values[i][t] for i,t in enumerate(x)])
    h=fp.add(residual[q],fp.linear(z,w["O"]))
    return fp.linear(h,U)


def transfer(seed,w,front,failed):
    before=old_failure(seed)
    for d in (32,128):
        require(np.array_equal(before,failed[64,d]),"width changed a strict verdict")
    start=perf_counter()
    rational={v:[] for v in (16,32,48)}
    eligible={v:0 for v in rational}
    ties={v:0 for v in rational}
    U=[row[:48] for row in w["U"]]
    digest=sha256()
    for value in before.tolist():
        x=decode(value,64)
        m=max(x)
        if m>=48:
            continue
        y=observed(w,front,x,U)
        digest.update(wire([value,y]))
        for v in rational:
            if m<v:
                eligible[v]+=1
                other=max(z for j,z in enumerate(y[:v]) if j!=m)
                ties[v]+=int(y[m]==other)
                if y[m]<=other:
                    rational[v].append(encode(x,v))
    results={}
    for v,ids in rational.items():
        require(np.array_equal(np.asarray(ids,np.uint32),failed[v,32]),"truncated exact transfer")
        results[str(v)]=dict(eligible=eligible[v],still_bad=len(ids),rescued=eligible[v]-len(ids),
                             target_ties=ties[v],retained_already_strict=v**4-eligible[v])
    return dict(original_failures=len(before),integer_recomputed=eligible[48],vocabulary=results,
                logit_digest=digest.hexdigest(),seconds=perf_counter()-start)


def spot(job,measured,ids,plan):
    t=perf_counter()
    task=measured["task"]
    w,source=model.loader(task)
    v,d=task["v"],task["d"]
    seed=task["seed"]
    header=measured["measured"]["header"]
    require(header["weights"]==model.signature(w) and header["archive"]==source and header["v"]==v
            and header["d"]==d and header["domain"]==v**4 and header["k"]==4,"packet scope")
    random=np.random.Generator(np.random.PCG64([*plan["sample"],seed,v,d]))
    selected=random.choice(v**4,size=plan["sample_count"],replace=False).tolist()
    selected+=[0,v**4-1,(v-1)*v**3]
    results=[]
    for idx in selected:
        x=decode(idx,v)
        y=fp.forward(w,x)
        m=max(x)
        j=max((i for i in range(v) if i!=m),key=y.__getitem__)
        gap=y[m]-y[j]
        offset=np.searchsorted(ids,idx)
        require(bool(offset<len(ids) and ids[offset]==idx)==(gap<=0),"sample sign disagreement")
        results.append([idx,m,j,gap])
    return dict(label=job["task"],uniform=plan["sample_count"],corners=3,rows=results,
                seconds=perf_counter()-t)


def check_front(actual,base):
    v,d=base
    first,scores,values=actual
    r=np.zeros((v,d),np.float32)
    x=np.zeros((4,v,d),np.float32)
    r[:,:32]=first[:v]
    x[:,:,:32]=values[:,:v]
    return dict(r_sha=sha256(r).hexdigest(),s_sha=sha256(scores[:v,:,:v].tobytes()).hexdigest(),
                v_sha=sha256(x).hexdigest())


def check_seed(payload):
    seed,cpu,jobs,plan,dest=payload
    psutil.Process().cpu_affinity([cpu])
    require(cpu not in (2,run.CPU),"audit core")
    t=perf_counter()
    w,_=model.sc.weights("4-64",seed)
    front=fp.front(w)
    base=tuple(fixed.as_float(a) for a in front)
    data={}
    samples=[]
    for job in jobs:
        check,measured,_,failed=post_inputs(job)
        task=measured["task"]
        v,d=task["v"],task["d"]
        require(seed==task["seed"] and (v,d) not in data and (v,d) in model.SHAPES,"job identity")
        data[v,d]=failed
        expected=check_front(base,(v,d))
        require(all(check["front"][key]==value for key,value in expected.items()),"integer front mismatch")
        samples.append(spot(job,measured,failed,plan))
    require(set(data)==set(model.SHAPES),"missing transformed condition")
    summary=transfer(seed,w,front,data)
    item=dict(seed=seed,checks=samples,transfer=summary,elapsed=perf_counter()-t,
              input_front_values=sum(x.size for x in base),cpu=cpu)
    folder=dest/str(seed)
    folder.mkdir()
    write(folder/"checked.json",item)
    print(seed,summary["integer_recomputed"],summary["vocabulary"],round(item["elapsed"],2),flush=True)
    return dict(seed=seed,digest=run.digest(folder/"checked.json"))


def execute(dest):
    require(dest.parent.resolve()==OUT.resolve(),"output path")
    psutil.Process().cpu_affinity([13,15,17,19])
    start=perf_counter()
    complete=json.loads((OUT/"complete.json").read_bytes())
    plan=json.loads(bound(OUT/"plan.json",complete["plan"]))
    require(plan==run.design() and len(complete["jobs"])==len(plan["jobs"])==50,"scope")
    dest.mkdir()
    sets={seed:[] for seed,_ in model.roster()}
    for row,task in zip(complete["jobs"],plan["jobs"],strict=True):
        require(row["task"]==task["label"],"order changed")
        sets[task["seed"]].append(row)
    cpus=(13,15,17,19)
    groups=[(seed,cpus[i%len(cpus)],items,plan,dest) for i,(seed,items) in enumerate(sets.items())]
    # Fixed per-seed ordering inside each worker to avoid core oversubscription.
    with ProcessPoolExecutor(max_workers=4) as pool:
        chunks=list(pool.map(block,[groups[i::4] for i in range(4)],chunksize=1))
    write(dest/"complete.json",dict(results=sorted([s for c in chunks for s in c],key=lambda z:z["seed"]),
         driver=run.digest(__file__),primary=run.digest(OUT/"complete.json"),old=ARCHIVE,
         seconds=perf_counter()-start))


def block(tasks):
    return [check_seed(t) for t in tasks]


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="integer",choices=("integer","integer_replay"))
    args=ap.parse_args()
    execute(OUT/args.out)
