"""Independent dense Boolean study, one training attempt, four ordered scopes."""
from ..trial import config as cf
from ..trial.config import write,put,require,digest,read,wire,signature,now
from ..trial import training
from ..perturb import study as trainer
from ..residue import study as old
from ..information import deploy,replay
from ..information.referee import policy as control
from ..exhaustive import engine as scan
from ..fast import engine as core
from . import policy,check
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from statistics import median
from contextlib import nullcontext
from io import BytesIO
import sys,os,argparse,traceback,subprocess,gzip
import psutil
import numpy as np


HERE=Path(__file__).resolve().parent
LOCK=HERE/"registered.json"
OUT=HERE/"new32"
SOURCES=("__init__.py","policy.py","check.py","tests.py","tests.json","study.py","summary.py","PROTOCOL.md",
         "../information/GAIN.md","../information/GROWTH.md","../information/gain.py","../information/gain.json",
         "../information/gain_review/PAIRING.md","old/summary.json","old/123/closed.json",
         "../information/referee/policy.py","../information/deploy.py","../information/tiles.cpp",
         "../information/replay.py","../information/strategy.py")
BUDGETS=(8,32,128,512,2048,8192,32768)


def register():
    require(digest(old.LOCK)=="88366c6ad37486e1f7cd7e0c10164ff434befe4ed3913fc4f54d84636572cf24","prior study")
    previous=old.check()["training"]["ordered"]
    used={124,125}|set(cf.lock.seeds()["prospective"])
    for a in cf.se.SHAPES:used.update(map(int,cf.se.manifest(a)))
    for data in (read(cf.LOCK)["protocol"]["enrollment"]["ordered"],
                 read(old.numeric.supplement.LOCK)["protocol"]["queue"]["ordered"],
                 read(old.numeric.LOCK)["program"]["allocation"]["ordered"],
                 read(trainer.LOCK)["protocol"]["extra"]["seeds"],previous):
        used.update(x["seed"] for x in data)
    active={t for base in used for t in cf.seed_streams(base).values()}
    queue=[]
    skipped=[]
    j=76000
    while len(queue)<32:
        j+=1
        seeds=cf.seed_streams(j)
        if j in used or len(set(seeds.values()))!=4 or active.intersection(seeds.values()):
            skipped.append(j)
            continue
        queue.append(dict(seed=j,shape="4-64",derived=seeds))
        active.update(seeds.values())
    return dict(prior=digest(old.LOCK),queue=queue,skipped=skipped,files={k:digest(HERE/k) for k in SOURCES},
               budgets=list(BUDGETS),methods=list(policy.METHODS),shapes=[list(s) for s in deploy.SHAPES])


def verify():
    data=read(LOCK)["program"]
    require(register()==data,"different protocol")
    return data


def enroll():
    require(not LOCK.exists() and not OUT.exists(),"already registered")
    put(LOCK,dict(utc=now(),program=register()))
    print(digest(LOCK),verify()["skipped"])


def key(shape):return "x".join(map(str,shape))


def generate(w,path,tiles,kernel,seed):
    start=perf_counter()
    model=core.prepare(kernel,w)
    times=dict(front=perf_counter()-start)
    all_shapes={}
    for a,b in deploy.SHAPES:
        shape=(a,b)
        dest=path/key(shape)
        prior=perf_counter()
        meta,table,locations=deploy.tile_data(tiles,model,shape)
        setup=perf_counter()-prior
        reports={}
        order=np.random.Generator(np.random.PCG64([20261222,892,seed,a,b])).permutation(policy.METHODS).tolist()
        for name in order:
            policy.plan.cache_clear()
            bill,raw,curve=policy.run(table,shape,name)
            before=perf_counter()
            f=dest/(name+".gz")
            write(f,gzip.compress(raw,compresslevel=2,mtime=0))
            reports[name]=dict(bill,artifact=sha256(raw).hexdigest(),trace=sha256(curve).hexdigest(),
                     archive_s=perf_counter()-before,bytes=f.stat().st_size)
        all_shapes[key(shape)]=dict(order=order,meta=meta,locations=signature(locations),
                          setup_s=setup,costs=reports)
    put(path/"sealed.json",dict(shapes=all_shapes,weight=signature(w),utc=now(),front=times["front"]))


def replay_all(w,path,tiles,kernel):
    doc=read(path/"sealed.json")
    require(doc["weight"]==signature(w),"identity")
    tic=perf_counter()
    model=core.prepare(kernel,w)
    prep=perf_counter()-tic
    records=[]
    pending=[]
    for shape in deploy.SHAPES:
        dest=path/key(shape)
        rec=doc["shapes"][key(shape)]
        tic=perf_counter()
        meta,table,locations=deploy.tile_data(tiles,model,shape)
        require(control._origin(meta,table,locations)==shape and wire(meta)==wire(rec["meta"]) and
                 signature(locations)==rec["locations"],"table identity")
        relation=replay.masks(shape,table)
        origin=perf_counter()-tic
        pending.append((shape,locations,relation))
        require(set(rec["costs"])==set(policy.METHODS),"policies")
        for name in policy.METHODS:
            receipt=rec["costs"][name]
            before=perf_counter()
            curve,proof=check.verdict(dest,shape,table,relation,name,receipt)
            elapsed=perf_counter()-before
            s=int(curve[-1])
            r=meta["dirty"]
            limit=len(curve)-1
            R=r*prod2(shape)
            def gain(k):return R-int(curve[min(k,limit)])
            area=(2*s+1)*R-int(np.sum(curve[:2*s+1]))-max(0,2*s-limit)*s
            require(0<=area<=(R-s)*(2*s+1) and s>=r,"area")
            records.append(dict(shape=key(shape),method=name,roots=r,scope=meta["scope"],outside=meta["excluded"],
                      initial=meta["initial"],s=s,room=R-s,steps=limit,visits=receipt["directional_visits"],
                      checks=proof,calls=receipt["rechecks"],bytes=receipt["bytes"],
                      generate_s=receipt["seconds"],serialize_s=receipt["archive_s"],
                      verify_s=elapsed,common_s=origin+prep+doc["front"]+rec["setup_s"],
                      full_s=receipt["seconds"]+receipt["archive_s"]+elapsed+origin+prep+doc["front"]+rec["setup_s"],
                      first=gain(s-r+1),s_gain=gain(s),twice_gain=gain(2*s),area=area,
                      **{f"b{b}":gain(b) for b in BUDGETS}))
    return records,pending


def prod2(shape):return shape[0]*shape[1]


def run(w,path,libs,seed,development=False):
    tiles,kernel,direct=libs
    tic=perf_counter()
    generate(w,path,tiles,kernel,seed)
    rows,pending=replay_all(w,path,tiles,kernel)
    put(path/"replayed.json",dict(rows=rows,sealed=digest(path/"sealed.json"),utc=now()))
    f0=scan.scan(direct,w,strict_only=True)
    negative=f0.pop("failed")
    f0.pop("low")
    f=BytesIO()
    np.save(f,negative,allow_pickle=False)
    write(path/"failure_ids.npy",f.getvalue())
    truths={key(shape):replay.failed_members(shape,loc,rel,negative) for shape,loc,rel in pending}
    put(path/"truth.json",dict(utc=now(),full=f0,failed=sha256(negative).hexdigest(),checks=truths))
    mem=psutil.Process().memory_info()
    put(path/"closed.json",dict(seed=seed,development=development,elapsed=perf_counter()-tic,
        peak=getattr(mem,"peak_wset",mem.rss),files={f.relative_to(path).as_posix():digest(f)
                for f in path.rglob("*") if f.is_file()},utc=now()))


def repeat(w,path,tiles,kernel):
    rows,checks=replay_all(w,path,tiles,kernel)
    stored=read(path/"replayed.json")
    require(stored["sealed"]==digest(path/"sealed.json"),"receipt")
    strip=lambda z:[{k:v for k,v in x.items() if not k.endswith("_s")} for x in z]
    require(wire(strip(rows))==wire(strip(stored["rows"])),"different replay")
    truth=read(path/"truth.json")
    negatives=np.load(path/"failure_ids.npy",allow_pickle=False)
    require(sha256(negatives).hexdigest()==truth["failed"],"negative ids")
    for shape,loc,rel in checks:
        require(truth["checks"][key(shape)]==replay.failed_members(shape,loc,rel,negatives),"member drift")


def worker(i,audit,pilot):
    psutil.Process().cpu_affinity([[12,20][i]])
    tr=training.shaped(training.original(),"4-64")
    entries=[dict(seed=123)] if pilot else verify()["queue"][i::2]
    dest=HERE/"old" if pilot else OUT
    with deploy.build() as (tiles,kernel,meta),(nullcontext() if audit else scan.build()) as direct:
        build=dest/f"build_{i}.json"
        if not build.exists():put(build,dict(tiles=meta,scan=direct.build_info))
        for entry in entries:
            seed=entry["seed"]
            path=dest/str(seed)
            init=not (path/"closed.json").exists()
            if init:
                require(not path.exists() and not audit,"unfinished trial")
                put(path/"attempt.json",dict(entry=entry,start=now(),lock="development" if pilot else digest(LOCK),number=1))
            else:
                saved=read(path/"closed.json")
                require(all(digest(path/k)==v for k,v in saved["files"].items()),"changed source")
            try:
                if pilot:w=trainer.paired.source("official",123)()[0]
                else:
                    if init:trainer.train(tr,entry,path)
                    w,archive=trainer.audit_model(tr,entry,path)
                if init:run(w,path,(tiles,kernel,direct),seed,pilot)
                if audit or pilot:repeat(w,path,tiles,kernel)
            except Exception:
                if init:put(path/"unclosed.json",dict(utc=now(),reason=traceback.format_exc()))
                raise
            print(seed,"checked",flush=True)


def all_cases(audit):
    entries=verify()["queue"]
    log=OUT/"logs"
    log.mkdir(parents=True,exist_ok=True)
    active=[]
    for i in range(2):
        path=log/f"{os.getpid()}_{i}.log"
        cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.pairing.study","--worker",str(i)]
        if audit:cmd+=["--audit"]
        with path.open("xb") as out:
            active.append(subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,
                  creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0))
    failures=[i for i,f in enumerate(active) if f.wait()!=0]
    require(not failures,str(failures))
    values=[digest(OUT/str(e["seed"])/"closed.json") for e in entries]
    path=OUT/"receipts.json"
    if path.exists():require(values==read(path),"replay list")
    else:put(path,values)
    verify()
    print("complete",len(entries),audit)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--run",action="store_true")
    p.add_argument("--worker",type=int)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if a.create:enroll()
    elif a.pilot:worker(0,a.audit,True)
    elif a.worker is not None:worker(a.worker,a.audit,False)
    elif a.run:all_cases(a.audit)
    else:print(len(verify()["queue"]))
