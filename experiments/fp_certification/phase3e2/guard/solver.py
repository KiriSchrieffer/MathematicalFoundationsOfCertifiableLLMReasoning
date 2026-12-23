"""One-pass, label-free modifications of a fixed policy. All integer semantic tests."""
from collections import Counter
from fractions import Fraction
from math import prod
from time import perf_counter
import numpy as np
from ...phase3d2 import cells
from ..pipeline import require

T=cells.THRESHOLD
L=cells.GATE


def cut(cell,i,positions):
    parent,A,indices,m=cell
    good=set(positions)
    rest=[k for k in range(len(A[i])) if k not in good]
    require(good and rest and len(good)==len(positions) and all(type(k) is int for k in good)
            and len(good)+len(rest)==len(A[i]),"empty or repeated cut")
    for row in sorted(good),rest:
        ax=A.copy()
        ids=indices.copy()
        ax[i]=[A[i][t] for t in row]
        ids[i]=[indices[i][t] for t in row]
        yield parent,ax,ids,m


def mask(cell,i,scores,table,opt=False):
    # Importantly, neither selected index nor group data can mutate table.
    group=table[cell[2][i]]
    agg=(group.max(0) if opt else group.min(0))
    updated=group+(scores-agg)
    updated[:,cell[3]]=1<<62
    return updated.min(axis=1)


def guard(cell,base,gate,g,h,original):
    """Label-free terminal domination test G1."""
    a,b=original
    i=next(t for t,row in enumerate(cell[1]) if row!=a[1][t])
    valid=mask(cell,i,base,g)>=T
    eligible=mask(cell,i,gate,h)>=L
    col=cell[1][i]
    active={col[x] for x in np.flatnonzero(valid).tolist()}
    possible={col[x] for x in np.flatnonzero(eligible).tolist()}
    protected=0
    for child in original:
        items=set(child[1][i])
        if items<=active:
            protected+=len(items)
        elif items<=possible:
            return None
    if protected:
        if len(active)<=protected:return None
        axis=i
        keep=np.flatnonzero(valid).tolist()
    else:
        options=[]
        for j,row in enumerate(cell[1][:-1]):
            if len(row)<=1:continue
            safe=valid if j==i else mask(cell,j,base,g)>=T
            z=np.flatnonzero(safe).tolist()
            if z:options.append((Fraction(len(z),len(row)),-j,z))
        if not options:return None
        _,axis_neg,keep=max(options)
        axis=-axis_neg
    return axis,keep


def close(cell,base,g,h):
    """G2. Recover at most one cylinder and prove the complement permanently blocked."""
    maxima=sum((h[a].max(0) for a in cell[2]),np.zeros(64,np.int64))
    maxima[cell[3]]=1<<62
    if int(maxima.min())<L:return -1,[]
    for i,col in enumerate(cell[1][:-1]):
        if len(col)<=1:continue
        inactive=mask(cell,i,maxima,h,opt=True)<L
        if not np.any(inactive):continue
        safe=mask(cell,i,base,g)>=T
        if np.all(inactive|safe):
            require(not np.any(safe&inactive),"conflicting gate")
            z=np.flatnonzero(safe).tolist()
            return (i,z) if z else (-1,[])
    return None


def grow(start,g,h,bound,policy,version,depth=cells.DEPTH):
    require(type(depth) is int and 0<=depth<=4,"depth")
    require(policy in ("middle","signal") and version in ("terminal","prune","vanilla"),"configuration")
    batch=[(x,False) for x in start]
    ledger=[]
    costs=[]
    labels=[]
    trace=[]
    for d in range(depth+1):
        tick=perf_counter()
        parents=[s[0] for s in batch]
        base=cells.bounds(parents,g)
        signal=cells.bounds(parents,h)
        children=[]
        c=Counter()
        timing=Counter()
        for (cell,closed),row,gate in zip(batch,base,signal,strict=True):
            key,axes,ids,m=cell
            index=len(ledger)
            size=prod(map(len,axes))
            floor=int(row.min())
            approved=received=int(floor>=T)
            low=int(gate.min())
            c.update(nodes=1,inspected=size,options=sum(map(len,axes)))
            if not approved and low>=L:
                before=perf_counter()
                rivals=np.flatnonzero(row<T).tolist()
                evidence=bound.prove(axes,rivals)
                received=int(all(z["weighted"]>0 for z in evidence))
                labels.append([index,evidence])
                timing["numerical"]+=perf_counter()-before
                c.update(H_calls=1,H_direction=len(rivals))
            ledger.append([key,d,axes,approved,received,size,floor,low])
            if closed:require(not approved and low<L,"invalid early stop")
            if closed or size==1 or approved or d==depth:continue
            if version=="prune" and low<L:
                before=perf_counter()
                result=close(cell,row,g,h)
                timing["test_prune"]+=perf_counter()-before
                if result is not None:
                    i,indices=result
                    if i<0:
                        trace.append([index,"retire"])
                        c["retired"]+=1
                    else:
                        positive,negative=cut(cell,i,indices)
                        children.extend([(positive,False),(negative,True)])
                        trace.append([index,"finish",i,positive[1][i]])
                        c["finish"]+=1
                    continue
            before=perf_counter()
            proposed=list(cells.bisect(cell,row,g,policy))
            timing["default"]+=perf_counter()-before
            if d+1==depth and version!="vanilla" and low<L:
                before=perf_counter()
                replacement=guard(cell,row,gate,g,h,proposed)
                if replacement is not None:
                    i,indices=replacement
                    proposed=list(cut(cell,i,indices))
                    trace.append([index,"rescue",i,proposed[0][1][i]])
                    c["rescued"]+=1
                timing["test_rescue"]+=perf_counter()-before
            for pair in proposed:children.append((pair,False))
        batch=children
        costs.append(dict(depth=d,counts=dict(c),timing=dict(timing),seconds=perf_counter()-tick))
    return dict(records=ledger,proofs=labels),trace,costs
