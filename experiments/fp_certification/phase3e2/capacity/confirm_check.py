"""Post-proposal checks of a fixed residual forest, without any F0 reference.

Reconstruct the canonical 44-bit rows using the exact integer projection.
A second interval DP and an exhaustive three-corner ordering test validate
the chosen lower and upper curves. No model path is accessed in this file.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import permutations,product
from math import prod
from operator import index
import json
import numpy as np

from ...phase3c import arithmetic as fp
from ...phase3c.checker import validate
from ...phase3d.coeff import coefficients

Q=1<<44
D=64**4


def require(test,reason):
    if not test:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj,separators=(",",":"),sort_keys=True,allow_nan=False).encode("ascii")


def _int(x):
    require(not isinstance(x,(bool,np.bool_)),"boolean token or position")
    return int(index(x))


def _fresh(keys,data):
    expected=np.empty((len(keys),64),np.int64)
    intervals=[]
    for p in (3,3,2,1):
        intervals.append(((Q*((1<<24)-1)**p)>>(24*p),-((-Q*((1<<24)+1)**p)>>(24*p))))
    # Rebuild one slot at a time. The native fused fields and the production
    # row-mask sorting algorithm do not enter this calculation.
    for r,(q,m,M,slot,token) in enumerate(keys):
        weight=fp.exp_neg(fp.rn(data["scores"][q][slot][token]-M))
        lo,hi=weight>>105,-((-weight)>>105)
        x=data["a"][q,m].astype(object)-data["C"][q,m].astype(object)
        y=data["b"][m,slot,token].astype(object)-data["E"][m,slot,token].astype(object)
        l,u=intervals[slot]
        combined=np.minimum(x*l,x*u)//Q+y
        expected[r]=np.minimum(combined*lo,combined*hi)//Q
        expected[r,m]=0
    return expected


def inputs(w,start,edge):
    require(validate(w)==(4,64,32),"only K4 V64 d32")
    require(type(edge) is np.ndarray and edge.dtype==np.int64 and edge.ndim==2 and
            edge.shape[1]==64,"edge table")
    require(not edge.size or -(1<<59)<int(edge.min())<=int(edge.max())<1<<59,"unsafe fixed sums")
    require(isinstance(start,(list,tuple)),"ordered fixed cell list required")
    data=coefficients(w,44) if start else None
    keys=[None]*len(edge)
    normalized=[]
    seen={}
    volume=0
    for number,raw,indices,target in start:
        root,m=_int(number),_int(target)
        require(root>=0 and 0<=m<64 and len(raw)==len(indices)==4,"stage cell")
        axes=[list(map(_int,z)) for z in raw]
        ids=[list(map(_int,z)) for z in indices]
        require(all(0<len(a)==len(set(a))==len(row) and min(a)>=0 and max(a)<=m
                    for a,row in zip(axes,ids,strict=True)),"axis syntax")
        require(len(axes[-1])==1 and max(map(min,axes))==m,"query or target not fixed")
        q=axes[-1][0]
        score=[[data["scores"][q][i][t] for t in a] for i,a in enumerate(axes)]
        peak=max(map(max,score))
        pivot=next(i for i,row in enumerate(score) if peak in row)
        require(min(score[pivot])==peak,"first maximum changes in a cell")
        for i,(a,idlist) in enumerate(zip(axes,ids,strict=True)):
            for token,address in zip(a,idlist,strict=True):
                require(0<=address<len(keys),"edge address range")
                key=q,m,peak,i,token
                require(keys[address] is None or keys[address]==key,"edge address reused with other key")
                keys[address]=key
        # A bit for position 2, a dictionary for positions 0, 1 and 3.
        mask=sum(1<<t for t in axes[2])
        for a,b in product(axes[0],axes[1]):
            key=(a<<12)|(b<<6)|q
            prior=seen.get(key,0)
            require(not (prior&mask),"overlapping residual cells")
            seen[key]=prior|mask
        volume+=prod(map(len,axes))
        normalized.append((root,axes,ids,m))
    require(volume==sum(x.bit_count() for x in seen.values())<=D,"residual mass")
    require(all(k is not None for k in keys) and len(set(keys))==len(keys),"unbound or duplicate edge")
    reference=_fresh(keys,data) if keys else np.empty((0,64),np.int64)
    require(np.array_equal(reference,edge),"44-bit row differs from the model")
    require(len(normalized)==len(start),"partial table")
    return normalized,reference,dict(edge_rows=len(keys),residual_inputs=volume,
                 weights_sha256=sha256(encode(w)).hexdigest(),
                 cells_sha256=sha256(encode(normalized)).hexdigest(),
                 edge_sha256=sha256(edge.astype("<i8",copy=False).tobytes()).hexdigest())


def literal_masks(ids,m,i,j,ref):
    # This explicit per-pair check is separate from the threshold-sweep solver.
    parts=[ref[s] for s in ids]
    grid=sum(arr[:,None,:] if h==i else arr[None,:,:] if h==j else arr[0]
             for h,arr in enumerate(parts))
    grid[:,:,m]=16
    approve=grid.min(axis=2)>=16
    weights=np.left_shift(np.uint64(1),np.arange(len(ids[j]),dtype=np.uint64))
    return (approve.astype(np.uint64)@weights).tolist()


def _bits(word):
    return [i for i in range(word.bit_length()) if word>>i&1]


def verify_chains(rows,chains):
    seen=set()
    anchors=[]
    curves=[]
    reach={}
    for chain in chains:
        prior=0
        x=[]
        y=[]
        for index,(mask,owners) in enumerate(chain):
            require(prior!=mask and not prior&~mask and owners,"invalid row chain")
            prior=mask
            for u in owners:
                require(u not in seen and rows[u]==mask,"invalid chain assignment")
                seen.add(u)
            tail=[u for _,group in chain[index:] for u in group]
            r=sum(1<<u for u in tail)
            anchors.append((r,mask))
            x.append(len(tail))
            y.append(mask.bit_count())
        for j in _bits(prior):
            reach[j]=reach.get(j,0)+1
        # Last-corner recurrence. The production solver uses row prefixes.
        n=len(chain)
        layer=[x[j]*y[j] for j in range(n)]
        c=[0,max(layer)]
        for k in range(2,n+1):
            layer=[-1 if j<k-1 else max(layer[t]+x[j]*(y[j]-y[t]) for t in range(k-2,j))
                   for j in range(n)]
            c.append(max(layer))
        curves.append(c)
    require(seen=={i for i,x in enumerate(rows) if x},"missing row")
    require(len(anchors)==len(set(rows)-{0}),"split repeated neighborhoods")
    if len(chains)>1:
        # Minimum number of chains by an independent augmenting-path search.
        masks=sorted(set(rows)-{0})
        match={}
        def push(u,visited):
            for v in reversed(masks):
                if u==v or (u & ~v) or v in visited:
                    continue
                visited.add(v)
                if v not in match or push(match[v],visited):
                    match[v]=u
                    return True
            return False
        for a in reversed(masks):
            push(a,set())
        require(len(masks)-len(match)==len(chains),"nonminimum chain partition")
    marginal=sorted((b-a for c in curves for a,b in zip(c,c[1:])),reverse=True)
    lower=[0]
    for x in marginal:
        lower.append(lower[-1]+x)
    lam=max(reach.values(),default=0)
    upper=[min(lower[min(lam*j,len(anchors))],sum(c[min(j,len(c)-1)] for c in curves))
           for j in range(len(anchors)+1)]
    return anchors,lower,upper,lam


def packed(rect,width):
    rows,cols=rect
    return sum(cols<<(width*i) for i in _bits(rows))


def check_paths(rows,width,paths,lower,anchors,single_chain):
    support=sum(mask<<(width*i) for i,mask in enumerate(rows))
    values={}
    for name,path in paths.items():
        union=0
        track=[0]
        for r,c in path:
            require(r>0 and 0<c<1<<width,"vacant or overlarge box")
            rect=packed((r,c),width)
            require(not rect&~support and not rect&union,"ineligible or repeated member")
            union|=rect
            track.append(union.bit_count())
        require(union==support and len(track)==len(lower),"incomplete schedule")
        require(all(a<=b for a,b in zip(track,lower,strict=True)),"exceeds chain budget")
        values[name]=track
    atoms=[packed(rect,width) for rect in anchors]
    # Independent greedy certificate: all still-available anchors are considered.
    selected=0
    for box in paths["greedy"]:
        added=packed(box,width)
        candidates=[z&~selected for z in atoms]
        require(added==max(candidates,key=int.bit_count),"greedy or tie-breaking mismatch")
        selected|=added
    if single_chain and 1<=len(anchors)<=3:
        # Compare every order, preserving the best minimum over ALL budgets.
        def score(order):
            z=0
            ratio=Fraction(1)
            for k,i in enumerate(order,1):
                z|=atoms[i]
                ratio=min(ratio,Fraction(z.bit_count(),lower[k]))
            return ratio
        exact=max(score(order) for order in permutations(range(len(anchors))))
        chosen=min(Fraction(x,y) for x,y in zip(values["competitive"][1:],lower[1:],strict=True))
        greedy=min(Fraction(x,y) for x,y in zip(values["greedy"][1:],lower[1:],strict=True))
        require(chosen==exact and chosen>=Fraction(9,10) and
                8*chosen**3-4*chosen**2-4*chosen+1>=0,"three-corner guarantee")
        require(greedy>=Fraction(5,6) and 8*greedy**2-8*greedy+1>=0,"greedy three-corner bound")
    return values


def tiny(rows,width):
    """Independent unrestricted DP for small exceptional, non-Ferrers cells."""
    if len(rows)>4 or width>4 or sum(r.bit_count() for r in rows)>14:
        return None
    options=[]
    for r in range(1,1<<len(rows)):
        mask=(1<<width)-1
        for i in _bits(r):
            mask&=rows[i]
        v=mask
        while v:
            options.append(packed((r,v),width))
            v=(v-1)&mask
    states={0}
    exact=[0]
    for _ in range(len(set(rows)-{0})):
        states|={old|new for old in states for new in options if not old&new}
        exact.append(max(map(int.bit_count,states)))
    return exact
