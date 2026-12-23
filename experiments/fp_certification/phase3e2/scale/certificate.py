"""End-to-end coarse and rank-refined covers with an independently replayable witness."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from math import comb
import json
import gzip
import gc
import numpy as np
from ..pipeline import write,signature,wire,require
from . import engine as e,budget

RULE="scale-v1-S1-rank-F4-F3-u24-a150-grid44-strict40"
GRAPH="ordered-binary32-rne-gradual-no-fma-crsqrt-crexp-max-strict"


def pack(header,orders,flags):
    raw=wire(header)
    require(orders.dtype==np.int16 and flags.dtype==np.uint8,"array types")
    return len(raw).to_bytes(4,"little")+raw+orders.tobytes()+flags.tobytes()


def unpack(blob,expected):
    k,v,d=expected["shape"]
    size=2*v**3*(2+k)
    with gzip.GzipFile(fileobj=BytesIO(blob)) as f:raw=f.read(4+size+4097)
    n=int.from_bytes(raw[:4],"little")
    require(n<=4096 and len(raw)==4+n+size,"invalid packet length")
    h=json.loads(raw[4:4+n])
    require(wire(h)==raw[4:4+n] and set(h)==set(expected)|{"scores"} and
            all(h[key]==x for key,x in expected.items()),"scale header")
    require(type(h["scores"]) is str and len(h["scores"])==64,"score commitment")
    orders=np.frombuffer(raw,dtype="<i2",offset=n+4,count=2*v**3).reshape(2,v,v,v)
    flags=np.frombuffer(raw,dtype=np.uint8,offset=n+4+4*v**3).reshape(2,v,v,k,v)
    return h,orders,flags


def encode(result):
    joint=result[...,0]
    return np.where(joint==e.BIG,0,1+np.sum(result[...,:3]>=16,axis=-1,dtype=np.uint8)).astype(np.uint8)


def metadata(w,source):
    return dict(rule=RULE,graph=GRAPH,shape=list(e.validate(w)),weights=signature(w),source=source)


def generate(lib,t,header):
    k,v=t.k,t.v
    orders=np.full((2,v,v,v),-1,np.int16)
    flags=np.zeros((2,v,v,k,v),np.uint8)
    times=Counter()
    flags_sha=sha256()
    for q in range(v):
        a=perf_counter()
        z=e.enclosure(lib,t,q)
        b=perf_counter()
        base=e.coarse(lib,t,z,q)
        c=perf_counter()
        times["scale"]+=b-a
        times["base"]+=c-b
        for p in range(2):
            start=perf_counter()
            order,x=e.run_row(lib,t,z,q,p)
            times[("natural","mechanism")[p]]+=perf_counter()-start
            start=perf_counter()
            require(np.array_equal(x[:,:,0],base),"coarse extrema disagree")
            orders[p,q]=order
            flags[p,q]=encode(x)
            flags_sha.update(x)
            times["encode_compare"]+=perf_counter()-start
    h=dict(header,scores=flags_sha.hexdigest())
    return h,orders,flags,dict(times)


def stats(groups):
    totals=Counter(unlocked=0)
    ledger=budget.Ledger()
    v,_,k,_=groups.shape
    prefix=[[comb(k-1,n)*i**n for i in range(v)] for n in range(k)]
    for q in range(v):
        for m in range(q,v):
            records=groups[q,m]
            limit=(k-1-int(m>q)) if m else 0
            require(np.all(records[:limit+1,0]>0) and not records[limit+1:].any() and
                    not records[0,1:].any() and not records[:,m+1:].any() and
                    np.all(records[1:limit+1,1:m+1]>0),"wrong shape of covered ranks")
            for n in range(limit+1):
                row=records[n]
                base=int(row[0])
                size=prefix[n][m]
                totals["coarse_cells"]+=1
                totals["inputs"]+=size
                for label,threshold in (("joint",3),("separate",4),("signal",2)):
                    totals["coarse_"+label]+=int(base>=threshold)*size
                if n==0:
                    totals["fine_cells"]+=1
                    for label,threshold in (("joint",3),("separate",4),("signal",2)):
                        totals[label]+=int(base>=threshold)
                    ledger.free+=int(base>=3)
                    ledger.counts[0]+=int(base>=3)
                    totals["prefix"]+=int(base>=3)
                    continue
                totals["fine_cells"]+=m
                passed=row[1:m+1]>=3
                if base>=3:
                    require(np.all(passed),"coarse-implied violation")
                    ledger.free+=size
                    ledger.counts[0]+=1
                    totals["prefix"]+=size
                elif np.any(passed):
                    total=0
                    keys=np.flatnonzero(np.diff(passed,prepend=False,append=False))
                    require(len(keys)%2==0,"invalid runs")
                    for l,r in keys.reshape(-1,2).tolist():
                        cost=int(l>0)+int(r<m)
                        gain=prefix[n][r]-prefix[n][l]
                        require(cost in (1,2),"all ranks positive but coarse missing")
                        (ledger.unit if cost==1 else ledger.double).append(gain)
                        ledger.counts[cost]+=1
                        if l==0:totals["prefix"]+=gain
                        total+=gain
                    totals["unlocked"]+=total
                require((base>=3)==bool(np.all(passed)),"rank composition")
                if base>=4:require(np.all(row[1:m+1]>=4),"separate dominance")
    # Sum cardinalities independently by rank. No floating-point accumulation
    # even when a domain exceeds 2^64.
    for n in range(1,k):
        data=groups[:,:,n,1:]
        for label,threshold in (("joint",3),("separate",4),("signal",2)):
            counts=np.count_nonzero(data>=threshold,axis=(0,1))
            totals[label]+=sum(c*(prefix[n][r]-prefix[n][r-1]) for r,c in enumerate(counts.tolist(),1))
    require(totals["inputs"]==v**k and ledger.free==totals["coarse_joint"] and
            totals["joint"]==totals["coarse_joint"]+totals["unlocked"] and
            totals["separate"]<=totals["joint"]<=totals["signal"],"coverage accounting")
    cost=ledger.finish()
    require(cost["optimal"][-1]+ledger.free==totals["joint"],"budget optimum")
    totals["cost1"]=len(ledger.unit)
    totals["cost2"]=len(ledger.double)
    totals["full_cost"]=cost["cut_count"]
    totals["joint_gain"]=totals["joint"]-totals["separate"]
    totals["interior_gain"]=totals["joint"]-totals["prefix"]
    return dict(totals),cost


def verify(lib,t,header,orders,flags):
    k,v=t.k,t.v
    require(orders.shape==(2,v,v,v) and orders.dtype==np.int16 and
            flags.shape==(2,v,v,k,v) and flags.dtype==np.uint8,"scale body")
    hasher=sha256()
    times=Counter()
    profile=[Counter(),Counter()]
    for q in range(v):
        begin=perf_counter()
        z=e.enclosure(lib,t,q)
        times["scale"]+=perf_counter()-begin
        for p in range(2):
            start=perf_counter()
            order=np.ascontiguousarray(orders[p,q],np.int64)
            _,table=e.run_row(lib,t,z,q,p,order)
            times[("natural","mechanism")[p]]+=perf_counter()-start
            start=perf_counter()
            hasher.update(table)
            require(np.array_equal(flags[p,q],encode(table)),"bad status")
            times["status"]+=perf_counter()-start
            start=perf_counter()
            for where,name in [(table[:,:,0],"root"),(table[:,:,1:],"ranks")]:
                f,g=where[...,0],where[...,1]
                exists=f!=e.BIG
                counters=profile[p]
                counters[name+"_real"]=counters[name+"_real"]+int(np.count_nonzero(exists))
                counters[name+"_tighter"]+=int(np.sum(f>g))
                counters[name+"_flips"]+=int(np.sum((f>=16)&(g<16)))
                counters[name+"_max_gain_ticks"]=max(counters[name+"_max_gain_ticks"],int((f-g).max()))
            times["diagnostics"]+=perf_counter()-start
    require(hasher.hexdigest()==header["scores"],"wrong extrema or directions")
    require(np.array_equal(flags[0,:,:,0],flags[1,:,:,0]) and
            np.array_equal(flags[0,:,:,:,0],flags[1,:,:,:,0]),"coarse direction dependence")
    return dict(times),list(map(dict,profile))


def experiment(lib,loader,path):
    path=Path(path)
    a=perf_counter()
    w,source=loader()
    h=metadata(w,source)
    t=e.prepare(lib,w)
    b=perf_counter()
    info=t.timing
    header,orders,flags,search=generate(lib,t,h)
    c=perf_counter()
    raw=pack(header,orders,flags)
    blob=gzip.compress(raw,compresslevel=3,mtime=0)
    sizes=dict(raw=len(raw),compressed=len(blob),digest=sha256(blob).hexdigest())
    write(path,blob)
    d=perf_counter()
    del raw,blob,w,t,orders,flags
    gc.collect()
    w,source=loader()
    h=metadata(w,source)
    stored=path.read_bytes()
    require(sha256(stored).hexdigest()==sizes["digest"],"changed bytes")
    header,orders,flags=unpack(stored,h)
    f=perf_counter()
    t=e.prepare(lib,w)
    g=perf_counter()
    check,profile=verify(lib,t,header,orders,flags)
    i=perf_counter()
    details=[]
    curves=[]
    for p,group in enumerate(flags):
        tally,ledger=stats(group)
        details.append({"counts":tally,"lower_bound_profile":profile[p]})
        curves.append(ledger)
    j=perf_counter()
    report=dict(header=header,tables=[info,t.timing],bytes=sizes,search=search,check=check,
                natural=details[0],mechanism=details[1],
                times=dict(prepare=b-a,generate=c-b,write=d-c,reload=f-d,rebuild=g-f,verify=i-g,
                           aggregate=j-i,total=j-a,compile_separate=lib.meta["compile_s"]))
    return report,curves,orders,flags
