"""Restricted T2/T3 control certificate. Never extrapolate to all roots or arbitrary axes."""
from .rules import SCHEMA,GRAPH,KERNEL,AXIS
from .io import Weights,Reader,vector,uint,need,matches
from .scans import classify
from .arithmetic import Exact
from .native import Front,runtime
from .logic import losses
from contextlib import nullcontext
from math import isqrt
import numpy as np


def W(m,s,b):
    if b==0:return m*m
    if b==1:return m*s
    if b==3:return min((s-i)**2+i*(i+m-s) for i in range(s+1))
    q,r=divmod(s,b//2)
    return (b//2)*q*q+r*(2*q+1)


def check_matching(weight,certificate,expected,backend=None):
    w=Weights(weight,expected,template=True)
    m=w.v-1
    with Reader(certificate,32768) as file:
        head=file.next("T",2048)
        matches(head,["T",SCHEMA,GRAPH,KERNEL,AXIS,list(w.shape),w.sha,w.grid,[m,m,2]],"template scope")
        _,s,pairs=vector(file.next("D",4000),3)
        need(1<=uint(s,m//2),"empty matching")
        vector(pairs,s)
        occupied=set()
        reject=set()
        for edge in pairs:
            i,j=vector(edge,2)
            uint(i,m-1);uint(j,m-1)
            occupied.update((i,j))
            reject.add((i,j))
        need(len(occupied)==2*s,"matching alone is insufficient")
        with (runtime() if backend is None else nullcontext(backend)) as rt:
            f=Front(rt[0],w.arrays,m)
            prices=Exact(f).prices(m)
            seq=np.array([(a,b,m) for a in range(m) for b in range(m)],np.uint8)
            signs=classify(prices,seq,m)
            for a,z in zip(seq.tolist(),signs.tolist(),strict=True):
                need(z==(-1 if tuple(a[:2]) in reject else 1),"undetermined or wrong directed exception")
        # D=1. T2 applies to the matching with 2s distinct symbols.
        # The last entry includes all larger budgets.
        dead=tuple(range(2,2*s+1,2))
        rest=losses(m,2,dead)
        rank=[m*m-rest[min(b,m-1)] for b in range(2*s+1)]
        axis=[m*m-W(m,s,b) for b in range(2*s+1)]
        threshold=4*s-isqrt(3*s*s+1)
        matches(file.next("T3",12000),["T3",rank,axis,threshold,int(m>4*s),int(m>=threshold)],
                "structural separation")
        need(all(x<y for x,y in zip(rank[2:],axis[2:])) and
             ((rank[1]>axis[1])==(m>4*s)) and ((rank[1]==axis[1])==(m==4*s)) and
             all(y-x==2*s*s for x,y in list(zip(rank,axis))[2::2])==(m>=threshold),"threshold")
        token=file.finish()
        return dict(status="ACCEPT",claim="matching",weight=w.sha,root=[m,m,2],domain=m*m,
                    rank=rank,axis=axis,true_count=m*m-s,least_m=threshold,sha=token)
