"""Pre-specified area with unbounded integer arithmetic. Never retrain an existing seed."""
from . import study as legacy
from .study import (cf,write,put,require,digest,read,wire,signature,now,training,trainer,old,
              deploy,replay,control,scan,core,policy,check,generate,key,BUDGETS,
              sha256,Path,perf_counter,nullcontext,BytesIO,sys,os,argparse,traceback,
              subprocess,gzip,psutil,np,HERE)

LOCK=HERE/"corrected.lock.json"
RECOVERY=HERE/"restored"
OUT=HERE/"validation"
SOURCES=("repair.py","report.py","ADJUSTMENT.md","integer_checks.json")


def increments(curve,s):
    """Accumulate the length of time that each newly certified point contributes."""
    return sum((int(curve[i-1])-int(curve[i]))*(2*s+1-i) for i in range(1,min(len(curve),2*s+1)))


def cases():
    # Preserve the original release times and include the first failing population.
    tr=training.shaped(training.original(),"4-64")
    proof=legacy.OUT/"76001"
    row=legacy.verify()["queue"][0]
    w=trainer.audit_model(tr,row,proof)[0]
    doc=read(proof/"sealed.json")
    rows=[]
    with deploy.build() as (tiles,kernel,_):
        model=core.prepare(kernel,w)
        for shape in deploy.SHAPES:
            meta,table,_=deploy.tile_data(tiles,model,shape)
            rel=replay.masks(shape,table)
            for name in policy.METHODS:
                record=doc["shapes"][key(shape)]["costs"][name]
                curve,_=check.verdict(proof/key(shape),shape,table,rel,name,record)
                s=int(curve[-1])
                u=len(curve)-1
                R=int(curve[0])
                a=R*(2*s+1)-sum(map(int,curve[:2*s+1]))-max(0,2*s-u)*s
                b=increments(curve,s)
                wrong=R*(2*s+1)-int(np.sum(curve[:2*s+1],dtype=np.uint32))-max(0,2*s-u)*s
                require(a==b and 0<=a<=(R-s)*(2*s+1) and wrong>=a,"integer area")
                rows.append(dict(name=name,shape=key(shape),checked=a,wrapped=wrong,limit=(R-s)*(2*s+1)))
    require(any(r["wrapped"]>r["limit"] for r in rows),"failed to reproduce")
    return rows


def build():
    prereg=legacy.verify()
    entries=prereg["queue"]
    sources={}
    for e in entries:
        p=legacy.OUT/str(e["seed"])
        if not p.is_dir():continue
        require((p/"training.json").is_file() and (p/"sealed.json").is_file(),"incomplete original")
        if not (p/"closed.json").exists():require((p/"unclosed.json").is_file(),"prior study active")
        sources[str(e["seed"])]={f.relative_to(p).as_posix():digest(f) for f in p.rglob("*") if f.is_file()}
    used=set(cf.lock.seeds()["prospective"])|{124,125}
    for name in cf.se.SHAPES:used.update(map(int,cf.se.manifest(name)))
    for group in (entries,read(old.LOCK)["policy"]["training"]["ordered"],
                  read(cf.LOCK)["protocol"]["enrollment"]["ordered"],read(old.numeric.LOCK)["program"]["allocation"]["ordered"],
                  read(old.numeric.supplement.LOCK)["protocol"]["queue"]["ordered"],
                  read(trainer.LOCK)["protocol"]["extra"]["seeds"]):
        used.update(x["seed"] for x in group)
    streams={x for seed in used for x in cf.seed_streams(seed).values()}
    new=[]
    skipped=[]
    seed=77000
    while len(new)<32:
        seed+=1
        names=cf.seed_streams(seed)
        if seed in used or len(set(names.values()))!=4 or streams.intersection(names.values()):
            skipped.append(seed)
            continue
        streams.update(names.values())
        new.append(dict(seed=seed,shape="4-64",derived=names))
    return dict(original=digest(legacy.LOCK),initial=sources,restored=entries,validation=new,
                skipped=skipped,files={p:digest(HERE/p) for p in SOURCES})


def verify():
    stored=read(LOCK)["content"]
    require(stored==build(),"amendment drift")
    return stored


def enroll():
    require(not LOCK.exists() and not RECOVERY.exists() and not OUT.exists(),"already started")
    put(LOCK,dict(utc=now(),content=build()))
    print(digest(LOCK),len(verify()["initial"]))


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
            area=(2*s+1)*R-sum(map(int,curve[:2*s+1]))-max(0,2*s-limit)*s
            require(area==increments(curve,s),"integral mismatch")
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



def worker(i,audit,scope):
    psutil.Process().cpu_affinity([[12,20][i]])
    doc=verify()
    entries=doc[scope][i::2]
    dest=HERE/scope
    tr=training.shaped(training.original(),"4-64")
    with deploy.build() as (tiles,kernel,meta),(nullcontext() if audit else scan.build()) as direct:
        build_info=dest/f"build_{i}.json"
        if not build_info.exists():put(build_info,dict(tiles=meta,scan=direct.build_info))
        for row in entries:
            seed=row["seed"]
            p=dest/str(seed)
            source=legacy.OUT/str(seed)
            materialized=str(seed) in doc["initial"]
            fresh=not (p/"closed.json").exists()
            if fresh:
                require(not p.exists() and not audit,"unfinished amended trial")
                put(p/"attempt.json",dict(start=now(),entry=row,lock=digest(LOCK),number=1,
                        original=materialized,origin_seed=seed))
            else:
                c=read(p/"closed.json")
                require(all(digest(p/k)==v for k,v in c["files"].items()),"changed records")
            try:
                if fresh:
                    if materialized:
                        for name in ("model.npz","inputs.npz","train.csv","training.json"):
                            write(p/name,(source/name).read_bytes())
                    else:
                        require(not source.exists(),"never retrain")
                        trainer.train(tr,row,p)
                w,model_id=trainer.audit_model(tr,row,p)
                if fresh:run(w,p,(tiles,kernel,direct),seed,scope=="restored")
                if materialized:
                    for shape in deploy.SHAPES:
                        for name in policy.METHODS:
                            artifact=Path(key(shape))/(name+".gz")
                            require((p/artifact).read_bytes()==(source/artifact).read_bytes(),"changed proposal")
                    if (source/"closed.json").exists():
                        require(digest(source/"failure_ids.npy")==digest(p/"failure_ids.npy"),"different full result")
                if audit:repeat(w,p,tiles,kernel)
            except Exception:
                if fresh:put(p/"unclosed.json",dict(utc=now(),reason=traceback.format_exc()))
                raise
            print(seed,"checked",flush=True)


def runall(scope,audit):
    doc=verify()
    folder=HERE/scope
    logs=folder/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    children=[]
    for i in range(2):
        argv=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.pairing.repair","--scope",scope,
              "--worker",str(i)]
        if audit:argv.append("--audit")
        with (logs/f"{os.getpid()}_{i}.log").open("xb") as output:
            children.append(subprocess.Popen(argv,stdout=output,stderr=subprocess.STDOUT,
                        creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0))
    failed=[i for i,p in enumerate(children) if p.wait()!=0]
    require(not failed,str(failed))
    ids=[digest(folder/str(row["seed"])/"closed.json") for row in doc[scope]]
    target=folder/"receipts.json"
    if target.exists():require(read(target)==ids,"list changed")
    else:put(target,ids)
    verify()
    print(scope,len(ids),audit)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    p.add_argument("--boundary",action="store_true")
    p.add_argument("--save",action="store_true")
    p.add_argument("--scope",choices=("restored","validation"))
    p.add_argument("--worker",type=int)
    p.add_argument("--audit",action="store_true")
    opt=p.parse_args()
    if opt.create:enroll()
    elif opt.boundary:
        psutil.Process().cpu_affinity([14])
        result=cases()
        p=HERE/"integer_checks.json"
        if opt.save:put(p,result)
        else:require(read(p)==result,"diagnostic mismatch")
        print(len(result),sum(x["wrapped"]!=x["checked"] for x in result))
    elif opt.scope:
        if opt.worker is not None:worker(opt.worker,opt.audit,opt.scope)
        else:runall(opt.scope,opt.audit)
    else:print(verify()["skipped"])
