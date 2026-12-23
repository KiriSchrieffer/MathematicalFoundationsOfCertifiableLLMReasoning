"""Strict post-seal graph audits for the two short cohorts."""
from time import perf_counter
from pathlib import Path
from hashlib import sha256
import numpy as np
import os
import gc
from .config import put,gzput,require,digest,signature
from ..exhaustive import reference
from ..exhaustive.engine import as_float
from ...phase3c import arithmetic as fp
from ...phase3e import truth


def four(w,path,proved,ids):
    tic=perf_counter()
    result=truth.scan(w,path)
    put(path/"truth.json",result)
    failed=np.load(path/"fail.npy",allow_pickle=False)
    low=np.load(path/"low.npy",allow_pickle=False)
    require(result["weight_sha256"]==signature(w) and result["strict"]==proved["proved"] and
            len(failed)==proved["refuted"]+proved["ties"] and np.array_equal(ids,failed),
            "short-model nonpositive set mismatch")
    # The old scanner counts all ties among maxima. A top tie may be
    # entirely above the target. Determine target ties independently if needed.
    ties=[]
    if result["ties"]:
        lib,_,=truth._LIB
        from ...phase3c import exhaustive as f0
        arrays,_=f0.tables(lib,w)
        status=np.empty(64**3,np.uint8)
        for q in range(64):
            require(lib.scan(q,0,len(status),*arrays,status,np.empty(64,np.float32))==0,"tie review")
            for pid in np.flatnonzero(status&2).tolist():
                x=(pid//4096,(pid//64)%64,pid%64,q)
                y=fp.forward(w,x)
                require(y.count(max(y))>1,"bad tie")
                ties.append(dict(tokens=x,highest=max(y)==y[max(x)]))
        require(len(ties)==result["ties"],"tie census")
    target=sum(t["highest"] for t in ties)
    require(target==proved["ties"],"wrong target ties")
    return dict(domain=64**4,strict=result["strict"],failed=len(failed),wrong=len(failed)-target,
                target_ties=target,all_top_ties=result["ties"],ties=ties,
                low=len(low),elapsed_s=perf_counter()-tic),failed,low


def five(w,path,proved,ids):
    start=perf_counter()
    with reference.compile_lib() as (binary,info):
        lib=reference.attach(binary,info["binary"])
        try:
            raw={key:as_float(table) for key,table in w.items()}
            r=np.empty((64,32),np.float32)
            scores=np.empty((64,5,64),np.float32)
            val=np.empty((5,64,32),np.float32)
            shifts=np.empty((64,257,257),np.float32)
            require(lib.pre5(*(raw[z] for z in "EPQKV"),r,scores,val,shifts)==0,"reference front")
            for ref,model in zip((r,scores,val),fp.front(w),strict=True):
                require(np.array_equal(ref,as_float(model)),"front disagreement")
            lut=np.empty_like(shifts)
            require(lib.exponents(shifts.size,shifts,lut)==0 and np.array_equal(shifts>0,lut<0),"MPFR")
            del shifts
            status=np.empty(64**4,np.uint8)
            counts=np.zeros(8,np.int64)
            nonpositive=[]
            examples=[]
            wall=0
            for q in range(64):
                t=perf_counter()
                require(lib.direct5(q,r,scores,val,lut,raw["O"],raw["U"],status)==0,"direct scan")
                wall+=perf_counter()-t
                counts+=np.bincount(status,minlength=8)
                nonpositive.append(np.flatnonzero(status).astype(np.uint32)*64+q)
                for pos in np.flatnonzero(status&2).tolist():
                    x=[int(pos>>(6*j))&63 for j in range(3,-1,-1)]+[q]
                    y=fp.forward(w,x)
                    winners=[j for j,z in enumerate(y) if z==max(y)]
                    require(len(winners)>1 and bool(status[pos]&4)==(max(x) in winners),"top tie")
                    examples.append(dict(tokens=x,winners=winners,highest=max(x) in winners))
            failed=np.sort(np.concatenate(nonpositive))
            require(len(failed)+counts[0]==counts.sum()==64**5 and
                    not (counts[2] or counts[4] or counts[5]),"bad direct labels")
            target=int(counts[6]+counts[7])
            require(target==sum(t["highest"] for t in examples),"bad target tie count")
            stored=reference.persist(path/"failed.npy.gz",failed)
            audit=dict(domain=64**5,strict=int(counts[0]),failed=len(failed),target_ties=target,
                       wrong=len(failed)-target,all_top_ties=len(examples),ties=examples,
                       scan_only=wall,elapsed_s=perf_counter()-start)
            put(path/"truth.json",dict(**audit,weights=signature(w),library=info,counts=counts.tolist(),
                                      mpfr=lib.version().decode(),archive=stored))
            require(audit["strict"]==proved["proved"] and target==proved["ties"] and
                    audit["wrong"]==proved["refuted"] and np.array_equal(failed,ids),
                    "longer-model nonpositive set mismatch")
            return audit,failed
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
