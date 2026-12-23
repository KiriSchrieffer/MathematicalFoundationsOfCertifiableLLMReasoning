"""Split by first pivot and compute group costs. Never read labels or F0 here."""
from math import prod
from time import perf_counter
import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import require
from ..phase3d.coeff import coefficients
from .forest import leaves, boxes

BITS = 44
Q = 1 << BITS
THRESHOLD = 1 << (BITS-40)
# Includes the signal projection discrepancy and the difference between
# the denominator box and the interval for the actual rounded sum.
GATE = -(1 << (BITS-12))
DEPTH = 4


def pivots(axes, scores):
    """Disjoint product cells. Every tuple has exactly one first maximum score."""
    least = max(min(row[t] for t in axis) for row, axis in zip(scores,axes,strict=True))
    for i,axis in enumerate(axes):
        for M in sorted(set(scores[i][t] for t in axis if scores[i][t]>=least)):
            sub = [[t for t in choices if (scores[r][t]<M if r<i else
                    scores[r][t]==M if r==i else scores[r][t]<=M)] for r,choices in enumerate(axes)]
            if all(sub):
                yield sub,M


def root_cells(roots, scores):
    for number,(g,lo,hi,count,depth,score) in enumerate(roots):
        require(score<=0 and count>0, "not a residual leaf")
        q,m=g[:2]
        size=0
        for axes in boxes(g,lo,hi):
            for sub,M in pivots(axes,scores[q]):
                size+=prod(map(len,sub))
                yield number,sub,q,m,M
        require(size==count,"first-maximum membership")


def _qmul(x,lo,hi):
    """Floor of the lower product, in units 2^-44. Inputs have object dtype."""
    return x*np.where(x>=0,lo,hi) >> BITS


def edge_table(keys,c):
    """Batched, exact Python-integer implementation of the 3D projected kernel.
    One row per distinct (q,m,M,slot,token); no array of complete input tuples.
    """
    ends=[]
    for p in (3,3,2,1):
        ends.append([((2**24-1)**p*Q) >> (24*p), -((-(2**24+1)**p*Q) >> (24*p))])
    ends=np.array(ends,dtype=object)
    arrays=[np.empty((len(keys),64),dtype=np.int64) for _ in range(2)]
    scale=149-BITS
    for left in range(0,len(keys),2048):
        stop=min(left+2048,len(keys))
        block=keys[left:stop]
        q,m,i,t=np.asarray([(q,m,i,t) for q,m,M,i,t in block],np.int64).T
        raw=[fp.exp_neg(fp.rn(c["scores"][q0][i0][t0]-M)) for q0,m0,M,i0,t0 in block]
        hl=np.array([h >> scale for h in raw],dtype=object)[:,None]
        hh=np.array([-((-h) >> scale) for h in raw],dtype=object)[:,None]
        dl,dh=ends[i,0,None],ends[i,1,None]
        a=c["a"][q,m].astype(object)
        b=c["b"][m,i,t].astype(object)
        for array,alpha,beta in ((arrays[0],a-c["C"][q,m],b-c["E"][m,i,t]),(arrays[1],a,b)):
            ticks=_qmul(_qmul(alpha,dl,dh)+beta,hl,hh)
            array[left:stop]=ticks
            array[np.arange(left,stop),m]=0
    # Four terms are summed. Reject before any native addition could wrap.
    for a in arrays:
        require(a.min()>-(1<<59) and a.max()<1<<59,"unsafe edge magnitude")
    require(np.all(arrays[0]<=arrays[1]),"signal gate is not an upper relaxation")
    return arrays


def prepare(seed,w):
    begin=perf_counter()
    roots=leaves(seed)
    t1=perf_counter()
    c=coefficients(w,BITS)
    require(len(w["P"])==4 and len(w["E"])==64 and len(w["Q"])==32,"4-64-32 only")
    for name in ("a","b"):
        require(c[name].min()>=-128*Q and c[name].max()<128*Q,"signal range")
    for name in ("C","E"):
        require(0<=c[name].min() and c[name].max()<=Q,"penalty range")
    t2=perf_counter()
    indices={}
    cells=[]
    for number,sub,q,m,M in root_cells(roots,c["scores"]):
        ids=[[indices.setdefault((q,m,M,i,t),len(indices)) for t in axis] for i,axis in enumerate(sub)]
        cells.append((number,sub,ids,m))
    t3=perf_counter()
    base,signal=edge_table(list(indices),c)
    end=perf_counter()
    return cells,base,signal,dict(roots_s=t1-begin,coeff_s=t2-t1,partition_s=t3-t2,
                                  edge_s=end-t3,root_count=len(roots),edge_count=len(indices),
                                  total_s=end-begin)


def bounds(cells, table):
    # Locate the elementwise minimum separately in each axis, then sum.
    result=np.empty((len(cells),64),dtype=np.int64)
    for start in range(0,len(cells),2048):
        chunk=cells[start:start+2048]
        offsets=[]
        idx=[]
        for number,sub,ids,m in chunk:
            for axis in ids:
                offsets.append(len(idx))
                idx.extend(axis)
        low=np.minimum.reduceat(table[idx],offsets,axis=0).reshape(len(chunk),4,64)
        rows=low.sum(axis=1)
        rows[np.arange(len(chunk)),[cell[3] for cell in chunk]]=1<<62
        result[start:start+len(chunk)]=rows
    return result


def bisect(cell, values, edge, policy):
    """Largest salvaged fraction for the weakest rival. Label-free tie breaking."""
    root,axes,ids,m=cell
    j=int(values.argmin())
    worst=int(values[j])
    choices=[]
    for axis,items in enumerate(ids[:3]):
        if len(items)<2:
            continue
        if policy=="middle":
            choices.append(((0,len(items),-axis),axis,list(range(len(items))),len(items)//2))
            continue
        require(policy=="signal", "unknown split policy")
        costs=[int(edge[x,j]) for x in items]
        order=sorted(range(len(items)),key=lambda k:(costs[k],axes[axis][k]))
        lo=costs[order[0]]
        stop=sum(worst+v-lo<THRESHOLD for v in costs)
        require(0<stop<=len(items), "already accepted")
        # The threshold separates precisely the options that clear this rival.
        safe=len(items)-stop
        key=(safe/len(items),max(costs)-lo,len(items),-axis)
        choices.append((key,axis,order,stop if safe else len(items)//2))
    _,axis,order,cut=max(choices)
    for subset in (order[:cut],order[cut:]):
        a,e=axes.copy(),ids.copy()
        subset=sorted(subset)
        a[axis]=[axes[axis][k] for k in subset]
        e[axis]=[ids[axis][k] for k in subset]
        require(bool(a[axis]),"empty child")
        yield root,a,e,m
