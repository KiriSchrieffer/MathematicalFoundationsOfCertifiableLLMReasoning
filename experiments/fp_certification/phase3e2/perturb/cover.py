"""Interval projection and verified first-loss thresholds, starting at raw weights."""
from dataclasses import replace
from collections import Counter
from hashlib import sha256
from itertools import product
from time import perf_counter
import ctypes as ct
from math import prod
import numpy as np
from . import rows
from ..fast import engine as f,packet,box
from ..numerics import terminal
from ..pipeline import wire,require,signature
from ...phase3c import arithmetic as fp

I=fp.ONE
Q=1<<44


def projection(w,model,envelope):
    k,v,d=model.t.k,model.t.v,model.t.d
    c=f.Projection(w,k,v,d,model.front)
    lo=np.array([[min(x) for x in row] for row in envelope],dtype=object)
    hi=np.array([[max(x) for x in row] for row in envelope],dtype=object)
    absolute=np.maximum(abs(lo),abs(hi))
    r=np.array(c.r,dtype=object)
    vo=np.array(c.vo,dtype=object).reshape(k*v,d)
    z=np.array(c.z,dtype=object).reshape(k*v,d)
    co=c.coeff
    def floors(matrix,shift):
        positive=np.maximum(matrix,0)
        negative=np.minimum(matrix,0)
        left=(positive@lo+negative@hi)>>shift
        right=(-(positive@hi+negative@lo))>>shift
        return left,right
    a0,a1=floors(r,298-44)
    b0,b1=floors(vo,447-44)
    c0=np.asarray([co[7+j]+co[7+j+d] for j in range(d)],dtype=object)
    shift=(co[0]*I*I).bit_length()-1-44
    ca=(co[1]+co[2])*(abs(r)@absolute)+c0@absolute
    eb=(co[5]+co[6])*(z@absolute)
    ce=-((-(2*ca+co[3]))>>(shift+1))
    ee=-((-eb)>>shift)
    A=np.asarray(np.stack((a0,a1,ce),axis=-1),np.int64)
    B=np.asarray(np.stack((b0,b1,ee),axis=-1),np.int64).reshape(k,v,v,3)
    return A,B


def wider(model,h):
    require(model.lib.columns and model.lib.cached and model.lib.gate,"top-two projection")
    t=model.t
    envelope=rows.envelope(model.w["U"],h)
    pair=projection(model.w,model,envelope)
    a,b,C,E=[np.ascontiguousarray(x) for x in f.col.expand(pair)]
    require(-128*Q<=a.min()<=a.max()<=128*Q and -128*Q<=b.min()<=b.max()<=128*Q and
            0<=C.min()<=C.max()<=Q and 0<=E.min()<=E.max()<=Q,"enlarged projection range")
    require(np.all(a-C<=t.parts[0]-t.parts[2]) and np.all(b-E<=t.parts[1]-t.parts[3]),"nesting")
    def endpoints(x):
        return np.ascontiguousarray(np.stack((x[...,0]-x[...,2],x[...,2]-x[...,1]),axis=-1))
    arrays=(a,b,C,E,t.parts[4],np.ascontiguousarray(a.swapaxes(1,2)),np.ascontiguousarray(b.swapaxes(0,3)),
            endpoints(pair[0]),endpoints(pair[1]))
    if h==0:
        require(all(np.array_equal(x,y) for x,y in zip(arrays,t.parts,strict=True)),"not the nominal table")
    ptrs=(ct.c_void_p*len(arrays))(*(x.ctypes.data for x in arrays))
    return replace(model,t=replace(t,parts=arrays,ptrs=ptrs)),envelope


def split(row):
    i=1 if row[1].bit_count()>=row[2].bit_count() else 2
    codes=list(box.bits(row[i]))
    n=len(codes)//2
    require(n>0,"incomplete singleton")
    for part in (codes[:n],codes[n:]):
        child=list(row)
        child[i]=sum(1<<c for c in part)
        yield child


def decide(model,envelope,q,row,stats):
    options=box.axes(row,model.t.k,q)
    m=max(map(max,options))
    require(m==max(map(min,options)) and options[-1]==[q],"bad domain")
    rival=list(box.bits(row[3]))
    Y=terminal._box(model.w,model.front,options)
    lo,hi,wit=rows.judge(Y,model.w["U"],envelope,m,rival,stats)
    stats["boxes"]+=1
    if lo!=hi:
        stats["splits"]+=1
        for node in split(row):yield from decide(model,envelope,q,node,stats)
    else:yield row,(lo,wit)


def generate(lib,w,h):
    start=perf_counter()
    nominal=f.prepare(lib,w)
    model,envelope=wider(nominal,h)
    stored=[]
    labels=[]
    stats=Counter()
    tic=perf_counter()
    counts=Counter()
    for q in range(model.t.v):
        z=f.sc.enclosure(lib,model.t,q)
        matrix,info=f.propose_one(model,q,z)
        final=[]
        claims=[]
        counts["domain"]+=int(info[0])
        counts["safe_all"]+=int(info[0]-info[1]-info[2])
        counts["definite_fail"]+=int(info[1])
        counts["band"]+=int(info[2])
        counts["band_regions"]+=int(info[4])
        for row in matrix.tolist():
            if not row[3]:
                final.append(row)
                continue
            for child,decision in decide(model,envelope,q,row,stats):
                final.append(child)
                claims.append(decision)
        stored.append(np.array(final,np.uint64).reshape(-1,4))
        labels.append(claims)
    return dict(version="row-perturbation-1",weights=signature(w),h=h,counts=dict(counts),
             statistics=dict(stats),setup=tic-start,solve=perf_counter()-tic),stored,labels


def serialize(head,stored,labels):
    keys=dict(head)
    keys.pop("statistics")
    keys.pop("setup")
    keys.pop("solve")
    keys["labels"]=labels
    keys["sizes"]=[len(s) for s in stored]
    meta=wire(keys)
    return len(meta).to_bytes(8,"little")+meta+b"".join(x.tobytes() for x in stored)


def deserialize(blob):
    n=int.from_bytes(blob[:8],"little")
    require(1<=n<len(blob) and n<=64*1024**2,"header length")
    import json
    doc=json.loads(blob[8:8+n])
    require(wire(doc)==blob[8:8+n] and set(doc)=={"weights","version","labels","sizes","h","counts"},
            "metadata")
    require(doc["version"]=="row-perturbation-1" and type(doc["labels"]) is list and
            type(doc["sizes"]) is list,"schema")
    records=[]
    pos=8+n
    for k in doc["sizes"]:
        require(type(k) is int and 0<=k<=10000000 and pos+k*32<=len(blob),"entry length")
        records.append(np.frombuffer(blob,dtype="<u8",count=k*4,offset=pos).copy().reshape(k,4))
        pos+=k*32
    require(pos==len(blob),"trailing content")
    return doc,records
