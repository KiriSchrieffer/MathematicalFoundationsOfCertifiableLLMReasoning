"""Verify a residual cover without trusting search choices or precomputed masks.

Raw arrays identifying cells/edges are always rebuilt from a model by the
driver. Untrusted evidence never reaches a native pointer. No F0 labels.
"""
from collections import Counter
from itertools import product
from math import prod
import numpy as np

from ...phase3c.checker import require
from ...phase3d2.half import Bound
from ...phase3d2.experiment import wire
from ..numerics.verify import Checker
from ..diagnostics.prefix import pair_bound


def _subset(source,mask):
    require(type(mask) is int and 0<mask<1<<64,"mask syntax")
    selected=[i for i,x in enumerate(source) if mask>>x & 1]
    require(len(selected)==mask.bit_count(),"extra token")
    return selected


def _resolve(cell, coded):
    _,axes,idx,m=cell
    require(type(coded) is list and len(coded)==len(axes)-1 and len(axes[-1])==1,"axis code")
    s=[_subset(ax,word) for ax,word in zip(axes[:-1],coded,strict=True)]+[[0]]
    return [[axis[i] for i in keep] for axis,keep in zip(axes,s,strict=True)],[
            [axis[i] for i in keep] for axis,keep in zip(idx,s,strict=True)]


def _mins(edges, indexes):
    return sum((edges[axis].min(0) for axis in indexes),np.zeros(edges.shape[1],np.int64))


def _batch(edges,cells):
    for k in range(0,len(cells),4096):
        block=cells[k:k+4096]
        flat=[ar for c in block for ar in c[2]]
        pts=np.cumsum([0]+[len(a) for a in flat[:-1]])
        joined=np.fromiter((i for a in flat for i in a),dtype=np.int64)
        yield np.minimum.reduceat(edges[joined],pts,axis=0).reshape(len(block),len(block[0][1]),edges.shape[1]).sum(axis=1)


def verify(w,cells,edge,reverse,claims):
    require(type(claims) is list and len(claims)==len(cells),"missing cell")
    V=len(w["E"])
    K=len(w["P"])
    require(edge.shape==reverse.shape and edge.shape[1]==V<=64 and 2<=K<=32,"table shape")
    require(edge.dtype==reverse.dtype==np.int64,"table units")
    for a in [edge,reverse]:
        require(not a.size or -(1<<61)//K<a.min()<=a.max()<(1<<61)//K,"unsafe accumulation")
    positive,negative,unknown=Counter(),Counter(),Counter()
    amount=0
    proofs=Counter()
    bound=numeric=None
    for block,(lo,rev) in enumerate(zip(_batch(edge,cells),_batch(reverse,cells),strict=True)):
        for r,(plus,minus) in enumerate(zip(lo,rev,strict=True)):
            index=block*4096+r
            cell=cells[index]
            _,axes,idx,m=cell
            n=prod(map(len,axes))
            require(len(axes)==K and n>0 and max(map(min,axes))==m==max(map(max,axes)),
                    "domain mismatch")
            amount+=n
            code=claims[index]
            if type(code) is int:
                if code==0:
                    plus[m]=16
                    require(int(plus.min())>=16,"whole positive invalid")
                    positive["F4"]+=n
                else:
                    j=-code-1
                    require(0<=j<V and j!=m and int(minus[j])>=16,"whole reverse invalid")
                    negative["F4"]+=n
                proofs["whole"]+=1
                continue

            require(type(code) is list and 0<len(code)<=n,"missing partition")
            masks=[]
            volume=0
            for leaf in code:
                require(type(leaf) is list and len(leaf)>=2,"malformed entry")
                sub,ids=_resolve(cell,leaf[0])
                mass=prod(map(len,sub))
                volume+=mass
                for a in masks:
                    require(any(not (x&y) for x,y in zip(a,leaf[0],strict=True)),"overlap")
                masks.append(leaf[0])
                action=leaf[1]
                proofs["pieces"]+=1
                if type(action) is int and action<0:
                    j=-action-1
                    require(len(leaf)==2 and 0<=j<V and j!=m and
                            sum(int(reverse[axis,j].min()) for axis in ids)>=16,"opposite witness")
                    negative["F4"]+=mass
                    continue
                if action=="?":
                    require(len(leaf)==2,"malformed undecided leaf")
                    unknown["uncertain"]+=mass
                    continue
                vals=_mins(edge,ids)
                rivals=[j for j,x in enumerate(vals) if j!=m and x<16]
                if type(action) is int:
                    require(action==0 and len(leaf)==2 and not rivals,"positive rectangle failed")
                    positive["F4"]+=mass
                    proofs["positive_singleton"]+=int(mass==1)
                    continue

                if bound is None: bound=Bound(w)
                if action=="reverse":
                    require(len(leaf)==4 and type(leaf[2]) is int and leaf[2] in rivals and
                            type(leaf[3]) is int and leaf[3]>0,"invalid reverse proof")
                    yrange=bound.envelope(sub)["y"]
                    require(pair_bound(yrange,bound.U[leaf[2]],bound.U[m],len(yrange)-1)==leaf[3],
                            "reverse numerical proof failed")
                    negative["prefix"]+=mass
                    continue

                require(rivals and action in ("H","N") and len(leaf)==(3 if action=="H" else 4),
                        "invalid unresolved subproof")
                h=bound.prove(sub,rivals)
                require(wire(h)==wire(leaf[2]),"invalid group bounds")
                left=[a["rival"] for a in h if a["weighted"]<=0]
                if action=="H":
                    require(not left,"H unresolved")
                else:
                    if numeric is None:numeric=Checker(w,bound=bound)
                    require(left and numeric.accepts(sub,left,leaf[3]),"missing numerical evidence")
                positive[action]+=mass
                proofs[action+"_multi"]+=int(mass>1)
                proofs[action+"_single"]+=int(mass==1)
                proofs["positive_singleton"]+=int(mass==1)
            require(volume==n,"incomplete proof")
    require(sum(positive.values())+sum(negative.values())+sum(unknown.values())==amount,"volume")
    return dict(inputs=amount,positive=dict(positive),negative=dict(negative),unknown=dict(unknown),
                proofs=dict(proofs),proved=sum(positive.values()),refuted=sum(negative.values()))
