"""Verify the deterministic schedules on sealed, model-derived supports."""
from ..trial import config as cfg
from ..trial.config import (read,put,write,digest,wire,signature,require,now)
from ..pairing import repair as prev
from ..perturb import study as prep
from ..information import deploy,replay
from ..fast import engine as fp
from ..exhaustive import engine as oracle
from ..trial import training
from . import tables,solver,referee
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from io import BytesIO
from contextlib import nullcontext
import gzip,traceback,argparse,sys
import numpy as np
import psutil

HERE=Path(__file__).resolve().parent
LOCK=HERE/"registered.json"
HIST=HERE/"pilot"
FRESH=HERE/"validation"
SOURCES=("__init__.py","experiment.py","solver.py","referee.py","tables.py","small.py","small.json",
       "summary.py","PROTOCOL.md","../information/weighted.py","../information/weighted_fast.py",
       "../information/weighted_check.py","../information/weighted.json","../information/WEIGHTED.md",
       "../information/gain_review/prime.py","../information/gain_review/PRIME.md","../information/gain_review/prime.json",
       "../information/gain_review/prime_game.py","../information/gain_review/prime_game.json",
       "pilot/123/closed.json","pilot/summary.json")


def program():
    require(digest(prev.LOCK)=="96b045f21f4c6024d531a3ca96b36dbdd1307d41bf7bab93d3f4672e06358865","preceding amendment")
    content=prev.verify()
    used={124,125}|set(cfg.lock.seeds()["prospective"])
    for key in cfg.se.SHAPES:used.update(map(int,cfg.se.manifest(key)))
    for cohort in (content["restored"],content["validation"],prev.old.check()["training"]["ordered"],
            read(prep.LOCK)["protocol"]["extra"]["seeds"],prep.read(prep.NUMERICAL)["program"]["allocation"]["ordered"],
            read(prep.ACCESS)["protocol"]["queue"]["ordered"],read(cfg.LOCK)["protocol"]["enrollment"]["ordered"]):
        used.update(e["seed"] for e in cohort)
    streams={v for seed in used for v in cfg.seed_streams(seed).values()}
    assigned=[]
    skipped=[]
    k=78000
    while len(assigned)<16:
        k+=1
        group=cfg.seed_streams(k)
        if k in used or len(set(group.values()))!=4 or streams.intersection(group.values()):
            skipped.append(k)
            continue
        streams.update(group.values())
        assigned.append(dict(shape="4-64",seed=k,derived=group))
    return dict(entries=assigned,skipped=skipped,chain=digest(prev.LOCK),
                  files={p:digest(HERE/p) for p in SOURCES})


def check():
    spec=read(LOCK)["program"]
    require(spec==program(),"source drift")
    return spec


def register():
    require(not LOCK.exists() and not FRESH.exists(),"already started")
    put(LOCK,dict(utc=now(),program=program()))
    print(digest(LOCK),check()["skipped"])


def label(x):return "x".join(map(str,x))


def generate(w,base,tiles,lib,seed):
    start=perf_counter()
    full=fp.prepare(lib,w)
    setup=perf_counter()-start
    results={}
    for shape in tables.SHAPES:
        key=label(shape)
        t0=perf_counter()
        meta,table,loc=tables.tile_data(tiles,full,shape)
        cost=perf_counter()-t0
        methods={}
        order=np.random.Generator(np.random.PCG64([20261222,701,*shape,seed])).permutation(solver.ORDER).tolist()
        for name in order:
            if name in ("Weighted","Uniform"):costs,log,curve=solver.lines(table,loc,shape,name)
            else:costs,log,curve=solver.grid(table,shape,name)
            path=base/key/(name+".gz")
            stamp=perf_counter()
            write(path,gzip.compress(log,compresslevel=2,mtime=0))
            methods[name]=dict(costs,pack_s=perf_counter()-stamp,bytes=path.stat().st_size,
                            trace=sha256(curve).hexdigest(),log=sha256(log).hexdigest())
        results[key]=dict(meta=meta,locations=signature(loc),prepare_s=cost,order=order,methods=methods)
    put(base/"sealed.json",dict(weights=signature(w),front_s=setup,blocks=results,utc=now()))


def verify(w,base,tiles,lib):
    prior=read(base/"sealed.json")
    require(prior["weights"]==signature(w),"source")
    t=perf_counter()
    model=fp.prepare(lib,w)
    front=perf_counter()-t
    items=[]
    truth=[]
    for shape in tables.SHAPES:
        key=label(shape)
        entry=prior["blocks"][key]
        s=perf_counter()
        meta,table,loc=tables.tile_data(tiles,model,shape)
        require(wire(meta)==wire(entry["meta"]) and tables._origin(meta,table,loc)==shape and
            signature(loc)==entry["locations"],"domain")
        mask=replay.masks(shape,table)
        truth.append((key,shape,mask,loc))
        common=front+prior["front_s"]+entry["prepare_s"]+perf_counter()-s
        for name in solver.ORDER:
            rec=entry["methods"][name]
            t0=perf_counter()
            p=base/key/(name+".gz")
            raw=gzip.decompress(p.read_bytes())
            require(p.stat().st_size==rec["bytes"] and sha256(raw).hexdigest()==rec["log"],"file")
            load=perf_counter()-t0
            start=perf_counter()
            metrics=referee.rows(shape,mask,table,loc,name,raw,rec) if name in ("Weighted","Uniform") else (
                      referee.grid(shape,table,mask,name,raw,rec))
            audit=perf_counter()-start
            items.append(dict(shape=key,name=name,common_s=common,initial=meta["initial"],
                 scope=meta["scope"],outside=meta["excluded"],steps=rec["cuts"],byte_count=rec["bytes"],
                 directional_visits=rec["directional_visits"],flags=rec.get("flagged",0),
                 generate_s=rec["seconds"],pack_s=rec["pack_s"],load_s=load,check_s=audit,
                 all_s=rec["seconds"]+rec["pack_s"]+load+audit+common,**metrics))
    return items,truth


def execute(w,path,tiles,lib,scanner,seed):
    tic=perf_counter()
    generate(w,path,tiles,lib,seed)
    items,groups=verify(w,path,tiles,lib)
    put(path/"checked.json",dict(rows=items,seal=digest(path/"sealed.json"),utc=now()))
    res=oracle.scan(scanner,w,strict_only=True)
    nonpositive=res.pop("failed")
    res.pop("low")
    b=BytesIO()
    np.save(b,nonpositive,allow_pickle=False)
    write(path/"failure_ids.npy",b.getvalue())
    audit={key:replay.failed_members(shape,loc,rel,nonpositive) for key,shape,rel,loc in groups}
    put(path/"truth.json",dict(full=res,checks=audit,failed=sha256(nonpositive).hexdigest(),utc=now()))
    mem=psutil.Process().memory_info()
    put(path/"closed.json",dict(utc=now(),peak=getattr(mem,"peak_wset",mem.rss),total_s=perf_counter()-tic,
          files={p.relative_to(path).as_posix():digest(p) for p in path.rglob("*") if p.is_file()}))


def recheck(w,path,tiles,lib):
    items,groups=verify(w,path,tiles,lib)
    old=read(path/"checked.json")
    def prices(rows):return wire([{k:v for k,v in z.items() if type(v) is not float} for z in rows])
    require(prices(old["rows"])==prices(items) and digest(path/"sealed.json")==old["seal"],"changed schedule")
    doc=read(path/"truth.json")
    ids=np.load(path/"failure_ids.npy",allow_pickle=False)
    require(sha256(ids).hexdigest()==doc["failed"],"changed IDs")
    for key,shape,rel,loc in groups:
        require(doc["checks"][key]==replay.failed_members(shape,loc,rel,ids),"false positive or wrong group")


def run(pilot,audit):
    psutil.Process().cpu_affinity([12])
    roster=[dict(seed=123)] if pilot else check()["entries"]
    dest=HIST if pilot else FRESH
    tr=None if pilot else training.shaped(training.original(),"4-64")
    with deploy.build() as (tiles,lib,stamp),(nullcontext() if audit else oracle.build()) as scanner:
        if not (dest/"build.json").exists():put(dest/"build.json",dict(tiles=stamp,scan=scanner.build_info))
        for entry in roster:
            seed=entry["seed"]
            p=dest/str(seed)
            new=not (p/"closed.json").exists()
            if new:
                require(not audit and not p.exists(),"interrupted or absent record")
                put(p/"attempt.json",dict(entry=entry,start=now(),number=1,lock=None if pilot else digest(LOCK)))
            else:require(all(digest(p/k)==v for k,v in read(p/"closed.json")["files"].items()),"ledger")
            try:
                if pilot:w=prep.paired.source("official",seed)()[0]
                else:
                    if new:prep.train(tr,entry,p)
                    w,_=prep.audit_model(tr,entry,p)
                if new:execute(w,p,tiles,lib,scanner,seed)
                if pilot or audit:recheck(w,p,tiles,lib)
            except Exception:
                if new:put(p/"inactive.json",dict(utc=now(),reason=traceback.format_exc()))
                raise
            print(seed,"checked",flush=True)
    generation=[digest(dest/str(e["seed"])/"closed.json") for e in roster]
    index=dest/"receipts.json"
    if index.exists():require(read(index)==generation,"roster changed")
    else:put(index,generation)
    if not pilot:check()


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--create",action="store_true")
    a.add_argument("--pilot",action="store_true")
    a.add_argument("--run",action="store_true")
    a.add_argument("--audit",action="store_true")
    opt=a.parse_args()
    if opt.create:register()
    elif opt.pilot or opt.run:run(opt.pilot,opt.audit)
    else:print(len(check()["entries"]))
