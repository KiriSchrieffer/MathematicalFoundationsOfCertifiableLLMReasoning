"""Exploration after the paired run. Split by first occurrence, then by token interval.
The policy sees only conservative bounds. F0 is joined afterwards for auditing.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import os
import tempfile
import subprocess
import shutil
from time import perf_counter
import numpy as np

from . import engine,layout,analysis,tables
from .run import digest, HERE
from ..phase3c.checker import require


def first_groups(groups, indices):
    for parent in indices:
        q,m,n,S,mode,cut,pattern = groups[parent]
        if not n:
            yield [parent,m,m,m,m,m,m]
            continue
        for anchor in range(3):
            if not (pattern >> anchor & 1):
                continue
            lo,hi = [],[]
            for i in range(3):
                if not (pattern >> i & 1):
                    a=b=m
                elif i==anchor:
                    a=b=cut
                else:
                    a,b=0,cut-int(i<anchor)
                lo.append(a)
                hi.append(b)
            if min(hi)>=0:
                yield [parent,*lo,*hi]


def split(windows, reports):
    for win, rec in zip(windows.tolist(), reports.tolist(),strict=True):
        # Common refinement. Never subdivide a group of four inputs or less.
        if rec[0]<=4 or min(rec[2:])>0:
            continue
        axis=max(range(1,4),key=lambda i:win[i+3]-win[i])
        mid=(win[axis]+win[axis+3])//2
        left,right=win.copy(),win.copy()
        left[axis+3]=mid
        right[axis]=mid+1
        yield left
        yield right


def evaluate(lib,data,inputs,windows):
    result=np.empty((len(windows),6),dtype=np.int64)
    ptrs=(ct.c_void_p*len(data))(*(t.ctypes.data for t in data))
    arr=np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags="C_CONTIGUOUS")
    lib.restrict_groups.argtypes=[ct.POINTER(ct.c_void_p),arr,ct.c_int,arr,ct.c_int,arr]
    lib.restrict_groups.restype=ct.c_int
    rc=lib.restrict_groups(ptrs,inputs,len(inputs),windows,len(windows),result)
    require(rc==0 and (result[:,5]>=result[:,4]).all(),"invalid interval run")
    return result


def search(lib,data,rows,initial):
    start=perf_counter()
    packed=engine.packed(rows)[0]
    to_test=list(first_groups(rows,np.flatnonzero(initial<=0)))
    records=[]
    for depth in range(5):
        windows=np.array(to_test,dtype=np.int64).reshape((-1,7))
        if not len(windows):
            break
        tick=perf_counter()
        result=evaluate(lib,data,packed,windows)
        time=perf_counter()-tick
        records.append((windows,result,time))
        to_test=list(split(windows,result))
    return records,perf_counter()-start


def postcheck(seed,rows,original,records):
    # Reconstruct the complete set of IDs of each leaf independently from the
    # C-order IDs and its geometric description, including the parent predicate.
    _,key,subkey,bins=analysis._census(seed)
    lookup=np.full(64*64*4*65*8,-1,dtype=np.int32)
    lookup[[analysis._subkey(g) for g in rows]]=np.arange(len(rows))
    owner=lookup[subkey]
    require((owner>=0).all(),"refinement ID omitted")
    ordered=np.argsort(owner)
    offsets=np.searchsorted(owner[ordered],np.arange(len(rows)+1))
    with np.load(HERE/"results"/f"margins-{seed}.npz",allow_pickle=False) as f:
        x=np.array(np.unravel_index(f["ids"],(64,)*4)[:3],dtype=np.int16).T
    require(np.array_equal(np.diff(offsets),[layout.cardinality(g) for g in rows]),"parent census")
    selections=np.tile(original[owner]>0,(4,1))
    eligible=~selections[0]
    per_level=[]
    for depth,(wins,raw,time) in enumerate(records):
        seen=np.zeros(len(owner),bool)
        following=np.zeros(len(owner),bool)
        singleton=np.zeros(len(owner),bool)
        for row,res in zip(wins,raw,strict=True):
            i=row[0]
            ids=ordered[offsets[i]:offsets[i+1]]
            tokens=x[ids]
            part=ids[np.all((tokens>=row[1:4])&(tokens<=row[4:7]),axis=1)]
            require(len(part)==res[0] and not seen[part].any(),"interval census")
            seen[part]=True
            if not len(part):
                continue
            if len(part)==1:
                singleton[part]=True
            if len(part)>4 and res[2:].min()<=0:
                following[part]=True
            for j in range(4):
                if res[2+j]>0:
                    selections[j,part]=True
        require(np.array_equal(eligible,seen),"incomplete or overlapping layer")
        eligible=following
        counts=[np.bincount(bins[sel],minlength=8).tolist() for sel in selections]
        require(all(not hist[0] for hist in counts),"F0 failure in additional coverage")
        require(not np.any(selections[2] & ~selections[3]),"F4 lost an F3 item")
        per_level.append(dict(depth=depth,nonempty=int(np.count_nonzero(raw[:,0])),kernel_s=time,
                          inspected=int(seen.sum()),singleton_inputs=int(singleton.sum()),
                          direct_singleton_f4=int(((raw[:,0]==1)&(raw[:,5]>0)).sum()),
                          certified=[sum(a) for a in counts],bins=counts,
                          f4_over_f3=int((selections[3]&~selections[2]).sum())))
    return per_level


def run(seed, out):
    rows=layout.rows(seed,"refine")
    baseline=HERE/"results"/f"groups-{seed}.npz"
    report=json.loads((HERE/"results"/f"paired-{seed}.json").read_text("utf-8"))
    require(digest(baseline)==report["npz_sha256"],"input digest")
    with np.load(baseline,allow_pickle=False) as f:
        initial=f["refineF4"]
        require(all(np.array_equal(initial>0,f["refineF"+str(m)]>0) for m in range(1,4)),
                "expected a common residual set for this experiment")
    win=os.name=="nt"
    options=engine.FLAGS+(["-static"] if win else ["-fPIC"])
    cc=shutil.which(os.environ.get("CXX","g++"))
    with tempfile.TemporaryDirectory() as folder:
        target=Path(folder)/("extra.dll" if win else "extra.so")
        subprocess.run([cc,*options,str(HERE/"extra.cpp"),"-o",str(target)],check=True)
        build=dict(compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0],flags=options)
        lib=ct.CDLL(str(target))
        array=np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags="C_CONTIGUOUS")
        lib.measure.argtypes=[ct.POINTER(ct.c_void_p),array,ct.c_int,ct.c_int,array]
        lib.measure.restype=ct.c_int
        try:
            data,prep=tables.prepare(seed)
            flat=engine.measure(lib,data,engine.packed(rows),4)
            require(np.array_equal(engine.minima(flat,engine.packed(rows)),initial),"parent replay")
            records,elapsed=search(lib,data,rows,initial)
            repeat,_=search(lib,data,rows,initial)
            require(len(records)==len(repeat) and all(np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1])
                       for x,y in zip(records,repeat,strict=True)),"exploratory replay")
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
    levels=postcheck(seed,rows,initial,records)
    out.mkdir(parents=True,exist_ok=True)
    ledger=out/f"extra-{seed}.npz"
    if ledger.exists():
        raise FileExistsError("choose a new folder")
    np.savez_compressed(ledger,**{str(i):np.hstack((a,b)) for i,(a,b,_) in enumerate(records)})
    info=dict(seed=seed,levels=levels,prep_s=prep,incremental_s=elapsed,build=build,
              ledger_sha256=digest(ledger),source={p:digest(HERE/p) for p in ("extra.cpp","compare.cpp","extra.py")})
    with (out/f"extra-{seed}.json").open("x",encoding="utf8") as f:
        json.dump(info,f,indent=2)
    print(seed,elapsed,[(r["depth"],r["certified"]) for r in levels],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=(123,17194,1951))
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args=parser.parse_args()
    run(args.seed,args.out)
