"""Extract only groups with unresolved uniform-rank value; no truth labels.

The four endpoints here are checked against the first feasibility pass.
The actual all-budget DP is independent and runs on the saved profiles.
"""
from .base import (need,h,wire,mass,load,build,cohort,archive,oldfile,OUT,
                   neg,pack,sc)
from .planning import degrees,read_masks,DEST
import argparse,gzip,psutil,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hashlib import sha256


def getprofiles(lib,e,save):
    old=(DEST/"models"/f"{e['seed']}.json").read_bytes()
    sheet=json.loads(old)
    w,folder,proof=load(e)
    k,v,_=proof["header"]["shape"]
    need(proof["header"]["weights"]==sheet["weights"] and proof["content"]==sheet["order"],"order source")
    t=sc.prepare(lib,w) if k>5 else None
    if k<=5:
        raw=gzip.decompress((DEST/"short"/f"{e['seed']}.gz").read_bytes())
        buf=np.frombuffer(raw,dtype="<u8").reshape(v,v,k,v+1)
    active=[]
    num0=0
    sha=sha256()
    header=sha256()
    for q in range(v):
        arr=gzip.decompress(oldfile(folder/f"q{q}.gz"))
        header.update(arr)
        items=np.frombuffer(arr,"<i2").reshape(v,k,v,7)
        if t:
            z=sc.enclosure(lib,t,q)
            N=neg(lib,t,q,z)
        else:
            N=np.zeros((v,k,v+1,2),np.uint64)
            N[...,0]=buf[q]
        sha.update(pack(N))
        # A candidate certifying the entire root has no gap under any allocation.
        all_ok=(items[:,:,:,2]!=0).all(axis=2)
        for m,n in np.argwhere(~all_ok).tolist():
            need(m>=q and (n==0 or (m>0 and n<k-int(q<m))),"root")
            seen=int(N[m,n,v,0])
            if n==0:
                num0+=int(not seen)
                continue
            rows=items[m,n,:m]
            candidates=[tuple((np.flatnonzero(rows[:,i])+1).tolist()) for i in (2,4,6)]
            W=mass(k,n,v)
            if seen:outer,num,bad=degrees(m,read_masks(N,m,n,v))
            else:outer=list(range(1,m+1))
            def value(ns):return sum(W[r]-W[r-1] for r in ns)
            if max(map(value,candidates))==value(outer):continue
            active.append((q,m,n,seen,outer,*candidates))
    need(len(active)+sheet["roots_yes"]==sheet["roots"] and num0==sheet["n0_open"] and
         sha.hexdigest()==sheet["outer_mask"] and header.hexdigest()==sheet["order"],"pass1 consistency")
    result=wire(dict(sha=h(old),n0=num0,roots=active))
    archive(OUT/"profiles"/f"{e['seed']}.gz",gzip.compress(result,compresslevel=3,mtime=0),save)
    return len(active)


def chunk(batch,i,n,save):
    cores=psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([cores[i*len(cores)//n]])
    with build() as lib:
        total=0
        for e in batch:
            r=getprofiles(lib,e,save)
            print(e["seed"],r,flush=True)
            total+=r
        return total


def main(n,save):
    data=cohort()
    n=min(n,len(psutil.Process().cpu_affinity()))
    with ProcessPoolExecutor(max_workers=n) as pool:
        jobs=[pool.submit(chunk,data[i::n],i,n,save) for i in range(n)]
        print("nontrivial gaps",sum(j.result() for j in jobs))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--save",action="store_true")
    a.add_argument("--workers",type=int,default=4,choices=range(1,9))
    o=a.parse_args()
    main(o.workers,o.save)
