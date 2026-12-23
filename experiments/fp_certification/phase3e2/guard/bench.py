"""Non-loss audit, including a second exact re-generation of the named policy."""
import os
for env in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
from collections import Counter
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from itertools import product
import json
import gc
import gzip
import numpy as np
import psutil
from . import solver,check
from ..pipeline import wire,write,signature,require,stage
from .. import accelerated as ac
from ..verification.census import history,ids
from ..scripts.restore import OLD,ROOT,digest
from ..scripts import paired
from ..scripts.pilot import source
from ...phase3c import arithmetic as fp
from ...phase3d2 import half,experiment

HERE=ROOT/"guard"
V=("vanilla","terminal","prune")
B=("middle","signal")
RUNS=[a+"_"+b for a in B for b in V]


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def archive(path,payload):
    raw=wire(payload)
    binary=gzip.compress(raw,compresslevel=3,mtime=0)
    write(path,binary)
    return dict(raw=len(raw),bytes=len(binary),raw_digest=sha256(raw).hexdigest())


def prepare(lib,loader):
    tic=perf_counter()
    w,archive=loader()
    h,s,g,r,_,_,_=stage(w,lib)
    require(np.all(g<=r) and g.shape==r.shape and g.shape[1]==64,"edge ordering")
    box=half.Bound(w)
    return w,archive,h,s,g,r,box,perf_counter()-tic


def create(lib,loader,dest,seed):
    tic=perf_counter()
    w,key,header,s,g,h,box,setup=prepare(lib,loader)
    order=np.random.Generator(np.random.PCG64([20261222,81,seed])).permutation(RUNS).tolist()
    records={}
    for name in order:
        policy,version=name.split("_")
        fp.exp_neg.cache_clear()
        t0=perf_counter()
        ledger,trace,costs=solver.grow(s,g,h,box,policy,version)
        t1=perf_counter()
        payload=dict(ledger=ledger,trace=trace,policy=policy,version=version,header=header)
        saved=archive(dest/(name+".gz"),payload)
        used=perf_counter()
        records[name]=dict(**saved,solve=t1-t0,write=used-t1,levels=costs,changes=len(trace))
        del ledger,trace,payload
    obj=dict(identity=key,header=header,initial_s=setup,order=order,arms=records,generate=perf_counter()-tic)
    write(dest/"seal.json",wire(obj))
    return obj


def replay(lib,loader,dest):
    start=perf_counter()
    w,key,header,s,g,h,box,prep=prepare(lib,loader)
    original=json.loads((dest/"seal.json").read_bytes())
    require(header==original["header"] and key==original["identity"],"model identity")
    summary={}
    outcomes={}
    for policy in B:
        baseline=None
        for version in V:
            name=policy+"_"+version
            t0=perf_counter()
            data=unpack(dest/(name+".gz"))
            require(signature(data)==original["arms"][name]["raw_digest"] and data["header"]==header
                    and data["version"]==version and data["policy"]==policy,"receipt")
            t1=perf_counter()
            fp.exp_neg.cache_clear()
            validated=check.verify(s,g,h,box,policy,version,data["ledger"],data["trace"])
            t2=perf_counter()
            fp.exp_neg.cache_clear()
            if version=="vanilla":
                old,_=experiment.evaluate(s,g,h,box,policy)
                require(not data["trace"] and wire(old)==wire(data["ledger"]),"legacy control changed")
                baseline=validated
                del old
            else:
                rebuilt,actions,_=solver.grow(s,g,h,box,policy,version)
                require(wire(rebuilt)==wire(data["ledger"]) and wire(actions)==wire(data["trace"]),
                        "policy trace changed")
                del rebuilt,actions
            t3=perf_counter()
            diff=check.compare(baseline,validated,version)
            keep=dict(costs=validated["costs"],profile=validated["profile"],
                     corrections=validated["actions"],difference=diff,
                     elapsed=dict(load=t1-t0,verify=t2-t1,repeat=t3-t2,
                                  replay=validated["replay_s"],credit=validated["credit_s"],
                                  comparisons=perf_counter()-t3))
            outcomes[name]=set(validated["values"][1])
            summary[name]=keep
            del data,validated
    record=dict(weights=header["weights"],archive=key,rebuild_s=prep,arms=summary,prior=header["accepted"],
                total=perf_counter()-start)
    write(dest/"verified.json",wire(record))
    return outcomes,{i for group in s for i in ids(group[1])}


def after(dest,outcomes,rootpoints,failed,legacy=None):
    verified=json.loads((dest/"verified.json").read_bytes())
    wrong=set(failed.tolist())
    require(wrong<=rootpoints and len(rootpoints)+verified["prior"]==64**4,"initial set error")
    for name,accepted in outcomes.items():
        require(not wrong.intersection(accepted) and accepted<=rootpoints,"incorrect acceptance")
    if legacy:
        for method in B:
            fetched=unpack(legacy/(method+".json.gz"))
            local=unpack(dest/(method+"_vanilla.gz"))["ledger"]
            require(wire(local)==wire({k:fetched[k] for k in ("records","proofs")}),"old ledger different")
    status=dict(seal=digest(dest/"seal.json"),replay=digest(dest/"verified.json"),
                negative_ids=sha256(failed).hexdigest(),nonpositive=len(failed),
                verified_legacy=bool(legacy),false_accept=0,
                overlap={z:dict(signal_only=len(outcomes["signal_"+z]-outcomes["middle_"+z]),
                                middle_only=len(outcomes["middle_"+z]-outcomes["signal_"+z])) for z in V})
    write(dest/"checked.json",wire(status))
    return status


def historical(lib,panel,seed,path):
    load=source(panel,seed)
    start=perf_counter()
    seal=create(lib,load,path,seed)
    result,rootpoints=replay(lib,load,path)
    failed,_,_=history(panel,seed)
    after(path,result,rootpoints,failed,OLD/"results"/panel/str(seed))
    proc=psutil.Process().memory_info()
    done=dict(panel=panel,seed=seed,checked=digest(path/"checked.json"),time=perf_counter()-start,
              cumulative_peak_bytes=getattr(proc,"peak_wset",proc.rss))
    write(path/"done.json",wire(done))
    return done


def plan():
    return dict(files={k:digest(HERE/k) for k in ("__init__.py","PROTOCOL.md","THEORY.md","solver.py","check.py","bench.py")},
                dependency=digest(ROOT/"configs/PROSPECTIVE.lock.json"),roster=paired.paths())


def run():
    psutil.Process().cpu_affinity([15])
    out=HERE/"history_v1"
    conf=plan()
    metadata=out/"plan.json"
    if not metadata.is_file():write(metadata,wire(conf))
    require(metadata.read_bytes()==wire(conf),"changed design")
    records=[]
    with ac.build() as lib:
        if not (out/"build.json").exists():write(out/"build.json",wire(lib.build_info))
        for panel,seed in conf["roster"]:
            path=out/panel/str(seed)
            if not (path/"done.json").is_file():
                require(not path.exists(),"partial attempt in "+str(path))
                data=historical(lib,panel,seed,path)
                print(panel,seed,round(data["time"],2),flush=True)
                gc.collect()
            records.append([panel,seed,digest(path/"done.json")])
    require(metadata.read_bytes()==wire(plan()),"source drift")
    if not (out/"receipts.json").exists():write(out/"receipts.json",wire(records))
    else:require((out/"receipts.json").read_bytes()==wire(records),"receipts differ")


if __name__=="__main__":run()
