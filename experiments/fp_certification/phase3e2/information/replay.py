"""Separate order-free verifier on sorted forbidden relations and label audit."""
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from fractions import Fraction
import gzip
import json
import numpy as np
from . import deploy as d, strategy as s


def masks(shape,table):
    rows,cols=shape
    failures=[]
    for tile in table:
        by_row=[0]*rows
        for j,x,y in tile:
            perm=sorted(range(cols),key=lambda t:(y[t],t))
            ordered=[y[j] for j in perm]
            accum=[0]
            for v in perm:accum.append(accum[-1]|(1<<v))
            for a in range(rows):
                by_row[a]|=accum[bisect_left(ordered,16-x[a])]
        s.check(any(by_row),"not blocked")
        failures.append(tuple(by_row))
    return failures


def charge(shape,relation,data):
    a,b=shape
    X,Y=(1<<a)-1,(1<<b)-1
    todo={(root,X,Y) for root in range(len(relation))}
    s.check(len(data)%8==0,"byte length")
    arr=np.frombuffer(data,dtype="<u4").reshape((-1,2))
    curve=np.empty(1+len(arr),np.uint32)
    mass=len(relation)*a*b
    curve[0]=mass
    def dirty(root,x,y):
        while x:
            ix=x&-x
            if relation[root][ix.bit_length()-1]&y:return True
            x^=ix
        return False
    for i,(root,values) in enumerate(arr.tolist(),1):
        x=values&255;y=(values>>8)&255
        z=(values>>16)&255;t=(values>>24)&255
        s.check(min(x,y,z,t)>0 and ((x==z and not y&t) or (y==t and not x&z)),"not a binary cut")
        tag=root,x|z,y|t
        s.check(tag in todo,"unknown parent")
        todo.remove(tag)
        for a0,b0 in ((x,y),(z,t)):
            if dirty(root,a0,b0):
                todo.add((root,a0,b0))
            else:mass-=a0.bit_count()*b0.bit_count()
        curve[i]=mass
    s.check(mass==len(todo) and all(x.bit_count()==y.bit_count()==1 for _,x,y in todo),"not saturated")
    return curve


def coverage(curve,total,sat,b):
    h=min(b,len(curve)-1)
    return dict(used=h,accepted=total-int(curve[h]),recoverable_missed=int(curve[h])-sat)


def theorem(shape,name,curve,roots,dirty):
    if name not in ("Boolean","Four","Symbol"):return {}
    L={"Boolean":2,"Four":4,"Symbol":max(shape)}[name]
    N=shape[0]*shape[1]
    opt=[v for v,p in s.optimal(shape,L)]
    path=s.anytime(shape,L)
    on=s.volume_curve(shape,L,path)
    promised=s.floor_ratio(on,opt)
    sat=int(curve[-1])
    limit=max(on[0],sat*on[0])
    closest=limit
    for budget,x in enumerate(curve.tolist()):
        bound=s.value(on,sat,budget)
        s.check(x<=bound,("proved worst-case bound exceeded",name,budget,x,bound))
        closest=min(closest,bound-x)
    return dict(s=sat,roots=roots,dirty=dirty,diameter=len(path),minimax_applies=0<sat<=roots,
                ratio=str(promised),worst_slack=closest,optimal=opt,scheduled=on,path=path,
                budget_limit=len(path)*sat)


def array_ids(failed):
    ids=failed.astype(np.int64)
    x=[ids//64**i%64 for i in range(3,-1,-1)]
    return x,np.maximum.reduce(x)


def failed_members(shape,locations,relation,failed):
    """Independent coordinate mapping. Tests the retained-domain subset of every F0 failure."""
    a,b=shape
    # Compute which failures are in scope without consulting emitted blocks.
    (x,y,z,q),m=array_ids(failed)
    f=np.where(q==m,3,np.where(x==m,0,np.where(y==m,1,2)))
    row=np.where((f==0)|(f==3),y,x)
    col=np.where(f==2,y,z)
    dx=m+((f==0)|(f==3))
    dy=m+(f!=2)
    selected=(row<dx//a*a)&(col<dy//b*b)
    supported=failed[selected]
    # Reconstruct every uncovered point from the proof, without any score or F0 input.
    absent=[]
    for location,mask in zip(locations,relation,strict=True):
        q0,index,m0,first,constant,x0,y0=location
        for i,cols in enumerate(mask):
            for j in range(b):
                if not (cols>>j&1):continue
                v=[x0+i,y0+j]
                v.insert(first if first<3 else 0,constant)
                s.check(max(*v,q0)==m0 and (q0==m0 if first==3 else q0<m0 and v.index(m0)==first),
                        "inconsistent maximum")
                absent.append(((v[0]*64+v[1])*64+v[2])*64+q0)
    lost=np.asarray(sorted(absent),np.uint32)
    s.check((lost[1:]>lost[:-1]).all() and np.isin(supported,lost,assume_unique=True).all(),
            "true failure covered")
    return dict(nonpositive_in_scope=len(supported),obstacles=len(absent),true_misses=len(absent)-len(supported),
                actual_false_accept=0,omitted=sha256(lost).hexdigest())


def check(lib,model,shape,path,failed=None):
    start=perf_counter()
    seal=json.loads((path/"seal.json").read_bytes())
    root,table,loc=d.tile_data(lib,model,shape)
    s.check(d.wire(root)==d.wire(seal["settings"]["initial"]) and d.signature(model.w)==seal["settings"]["weight"]
            and d.signature(loc)==seal["settings"]["location_hash"],"model rebind")
    a=perf_counter()
    relation=masks(shape,table)
    cost=perf_counter()-a
    sat=sum(bits.bit_count() for t in relation for bits in t)
    result={}
    for name in d.METHODS:
        t0=perf_counter()
        record=seal["results"][name]
        blob=(path/(name+".gz")).read_bytes()
        content=gzip.decompress(blob)
        s.check(sha256(content).hexdigest()==record["artifact"] and len(blob)==record["bytes"],"cut log")
        t1=perf_counter()
        curve=charge(shape,relation,content)
        s.check(len(curve)==record["cuts"]+1 and sat==record["terminal"]==curve[-1]
                and sha256(curve).hexdigest()==record["trace"],"curve certificate")
        t2=perf_counter()
        report=theorem(shape,name,curve,root["roots"],root["dirty"])
        result[name]=dict(read_s=t1-t0,verify_s=t2-t1,theory=report,
            values={str(b):coverage(curve,root["scope"],sat,b) for b in d.BUDGETS},
            end={str(v):coverage(curve,root["scope"],sat,sat*v) for v in (1,2)},
            area_until_2s=int((2*sat+1)*int(curve[0])-sum(int(curve[min(i,len(curve)-1)]) for i in range(2*sat+1))))
    t3=perf_counter()
    audit=failed_members(shape,loc,relation,failed) if failed is not None else None
    if audit:s.check(sat==audit["obstacles"],"obstacle count")
    return dict(binding_s=a-start,relation_s=cost,oracle_s=perf_counter()-t3,
                elapsed=perf_counter()-start,views=result,s=sat,outcomes=audit)
