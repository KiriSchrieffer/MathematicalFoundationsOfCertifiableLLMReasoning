"""R4 independent cohorts and sealed replay. See PROTOCOL.md."""
from ..trial import config as cf
from ..trial.config import signature,require,digest,put,read,wire,gzread,gzput
from ..perturb import study as upstream
from ..rounding import study as numeric
from ..trial import training
from ..fast import engine as fast,packet
from ..exhaustive import engine as oracle
from . import prove,replay,score
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from contextlib import nullcontext
import numpy as np
import subprocess,os,sys,argparse,json,traceback,psutil

BASE=Path(__file__).resolve().parent
LOCK=BASE/"registered.json"
DEV=BASE/"development"
FINAL=BASE/"test"
COMPONENTS=("__init__.py","suffix.py","check.py","stress.py","stress.json","price.py","partial.py",
       "prove.py","replay.py","score.py","small.py","small.json","study.py","summary.py","THEORY.md","PROTOCOL.md")


def roster():
    main=read(cf.LOCK)["protocol"]["enrollment"]["ordered"]
    access=read(numeric.supplement.LOCK)["protocol"]["queue"]["ordered"]
    signed=read(numeric.LOCK)["program"]["allocation"]["ordered"]
    last=read(upstream.LOCK)["protocol"]["extra"]["seeds"]
    used={124,125}|set(cf.lock.seeds()["prospective"])
    for key in cf.se.SHAPES:used.update(map(int,cf.se.manifest(key)))
    used.update(x["seed"] for x in main+access+signed+last)
    reserved={v for x in used for v in cf.seed_streams(x).values()}
    trials=[]
    skipped=[]
    seed=75000
    while len(trials)<64:
        seed+=1
        streams=cf.seed_streams(seed)
        if seed in used or len(set(streams.values()))!=4 or reserved.intersection(streams.values()):
            skipped.append(seed)
            continue
        trials.append(dict(shape="5-64",seed=seed,derived=streams))
        reserved.update(streams.values())
    return dict(ordered=trials,skipped=skipped)


def profile():
    require(digest(upstream.LOCK)=="c6b2634ee86c5b0b7a796f122c5eabe02f45beb96afb73951e49816c13a0f8cc",
            "previous anchor")
    upstream.verify()
    numeric.check()
    return dict(prior=digest(upstream.LOCK),training=roster(),files={n:digest(BASE/n) for n in COMPONENTS},
        development=digest(DEV/"receipts.json"),summary=digest(DEV/"summary.json"))


def check():
    data=read(LOCK)
    require(data["policy"]==profile(),"R4 freeze drift")
    return data["policy"]


def bind():
    require(not LOCK.exists() and not FINAL.exists(),"existing R4 enrollment")
    put(LOCK,dict(utc=cf.now(),policy=profile()))
    print(digest(LOCK),check()["training"]["skipped"])


def evaluate(lib,direct,w,key,path,development):
    stamp=perf_counter()
    if development:
        p=numeric.NEW/path.name
        prior=read(p/"seal.json")
        require(prior["archive"]==key and digest(p/"groups.json.gz")==prior["measurement"]["receipt"],"old seal")
        table=gzread(p/"groups.json.gz")
        earlier=prior["measurement"]
    else:
        table,earlier=numeric.verify.replay(lib,w,path)
    start=perf_counter()
    proof=prove.many(w,table)
    computed=perf_counter()
    gzput(path/"proof.gz",proof)
    del proof
    candidate=gzread(path/"proof.gz")
    written=perf_counter()
    put(path/"sealed.json",dict(utc=cf.now(),weights=signature(w),archive=key,baseline=earlier,
            outputs=digest(path/"proof.gz"),sealed=signature(candidate),generation=computed-start,
            write_read=written-computed,bytes=(path/"proof.gz").stat().st_size))
    tick=perf_counter()
    replay.population(lib,w,table)
    pop=perf_counter()
    replay.verify(w,table,candidate)
    closed=perf_counter()
    put(path/"checked.json",dict(utc=cf.now(),population_s=pop-tick,independent_s=closed-pop,
                           results=score.results(w,table,candidate)))
    failed=None
    if not development:
        def restore():
            raw=(path/"model.npz").read_bytes()
            return cf.decode_weight(raw,"5-64"),sha256(raw).hexdigest()
        report,model,evidence,ids=packet.cycle(lib,restore,path/"sparse.gz",extra=True,extract=packet.materialize)
        put(path/"sparse.json",report)
        full=oracle.scan(direct,w,strict_only=True)
        failed=full.pop("failed")
        full.pop("low")
        require(np.array_equal(failed,ids) and report["verified"]["ties"]==full["target_ties"] and
                table["statistics"].get("band",0)==report["verified"]["band"],"direct audit discrepancy")
        put(path/"truth.json",dict(full,ids=sha256(failed).hexdigest()))
        original=numeric.enhance.audit(w,table,failed)
        put(path/"reference.json",original)
    start=perf_counter()
    rows,census=score.cross(w,table,candidate)
    put(path/"post.json",dict(utc=cf.now(),rows=rows,counts=census,audit_s=perf_counter()-start))
    usage=psutil.Process().memory_info()
    put(path/"closed.json",dict(utc=cf.now(),elapsed=perf_counter()-stamp,peak=getattr(usage,"peak_wset",usage.rss),
         digests={p.name:digest(p) for p in path.iterdir() if p.is_file()}))


def audit(lib,w,key,path,development):
    archive=read(path/"sealed.json")
    require(archive["archive"]==key and archive["weights"]==signature(w),"weight identity")
    table=gzread((numeric.NEW/path.name if development else path)/"groups.json.gz")
    prev=gzread(path/"proof.gz")
    if not development:
        earlier=numeric.enhance.generate(lib,w)
        require(wire(numeric.verify.strip(earlier))==wire(numeric.verify.strip(table)),"different previous bounds")
    require(archive["sealed"]==signature(prev)==signature(prove.many(w,table)),"regeneration")
    replay.population(lib,w,table)
    replay.verify(w,table,prev)
    require(wire(score.results(w,table,prev))==wire(read(path/"checked.json")["results"]),"new outcomes")
    rows,census=score.cross(w,table,prev)
    stored=read(path/"post.json")
    require(wire(rows)==wire(stored["rows"]) and wire(census)==wire(stored["counts"]),"member audit")


def cases(development):
    if development:return numeric.check()["allocation"]["ordered"]
    return check()["training"]["ordered"]


def worker(development,n,i,again):
    psutil.Process().cpu_affinity([([4,8,13,16] if development else [5,7,11,21])[i]])
    entries=cases(development)
    base=DEV if development else FINAL
    tr=training.shaped(training.original(),"5-64")
    with fast.build(standalone=True,columns=True,gate=True) as lib,(nullcontext() if development else oracle.build()) as scanner:
        build=base/f"build_{i}.json"
        if not build.exists():put(build,dict(fast=lib.meta,scanner=None if development else scanner.build_info))
        for row in entries[i::n]:
            seed=row["seed"]
            path=base/str(seed)
            fresh=not (path/"closed.json").exists()
            if fresh:
                require(not path.exists() and not again,"unfinished attempt")
                put(path/"attempt.json",dict(utc=cf.now(),entry=row,number=1,
                     lock=digest(numeric.LOCK if development else LOCK)))
            else:
                integrity=read(path/"closed.json")
                require(all(digest(path/k)==v for k,v in integrity["digests"].items()),"evidence")
            try:
                if development:w,key=numeric.verify_training(tr,row,numeric.NEW/str(seed))()
                else:
                    if fresh:upstream.train(tr,row,path)
                    w,key=upstream.audit_model(tr,row,path)
                if fresh:evaluate(lib,scanner,w,key,path,development)
                elif again:audit(lib,w,key,path,development)
            except Exception:
                if fresh:put(path/"inactive.json",dict(reason=traceback.format_exc(),utc=cf.now()))
                raise
            print(seed,"checked",flush=True)
    require(entries==cases(development),"roster changed")


def all_jobs(mode,n,again):
    development=mode=="development"
    base=DEV if development else FINAL
    log=base/"logs"
    log.mkdir(parents=True,exist_ok=True)
    entries=cases(development)
    jobs=[]
    for worker_id in range(n):
        cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.residue.study",
             "--scope",mode,"--workers",str(n),"--worker",str(worker_id)]
        if again:cmd.append("--audit")
        p=log/f"{os.getpid()}-{worker_id}.log"
        with p.open("xb") as out:
            job=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,
                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        jobs.append((job,p))
    failures=[f.name for job,f in jobs if job.wait()!=0]
    require(not failures,str(failures))
    receipts=[digest(base/str(r["seed"])/"closed.json") for r in entries]
    path=base/"receipts.json"
    if path.exists():require(receipts==read(path),"enrollment drift")
    else:put(path,receipts)
    print(mode,len(entries),again)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--scope",choices=("development","test"))
    ap.add_argument("--workers",type=int,default=4,choices=range(1,5))
    ap.add_argument("--worker",type=int)
    ap.add_argument("--audit",action="store_true")
    args=ap.parse_args()
    if args.create:bind()
    elif args.scope:
        if args.worker is not None:worker(args.scope=="development",args.workers,args.worker,args.audit)
        else:all_jobs(args.scope,args.workers,args.audit)
    else:print(len(check()["training"]["ordered"]))
