"""A two-sided certificate for finite product cells. No F0, labels, archives or seed heuristics.

Fixed graph. Proposer: use a sorted threshold relation on the last two
nonconstant axes, then send only the uncertainty band to numerical refinement.
Verifier: separate module verification/cover.py. Zero means F4 positive, a
negative int identifies a single strict reverse witness. Leaves of type H and
N carry only the proof directions which have not been resolved more cheaply.
"""
from collections import defaultdict, Counter
from itertools import product
from math import prod
from time import perf_counter
import numpy as np

from ..phase3c.checker import require
from ..phase3d2.cells import THRESHOLD as T
from ..phase3d2.half import Bound
from .numerics.numeric import Numeric
from .diagnostics.prefix import pair_bound


def subset(cell,subsets):
    root,axes,ids,m=cell
    sel=[[i for i,v in enumerate(col) if v in sub] for col,sub in zip(axes,subsets,strict=True)]
    return (root,[[axis[i] for i in choices] for axis,choices in zip(axes,sel,strict=True)],
            [[row[i] for i in choices] for row,choices in zip(ids,sel,strict=True)],m)


def volume(axes):
    return prod(map(len,axes))


def all_minima(start,table):
    """A distinct reduction for the generator, also used in tiny-domain tests."""
    dst=np.empty((len(start),table.shape[1]),np.int64)
    for i in range(0,len(start),2048):
        bundle=start[i:i+2048]
        scores=np.zeros((len(bundle),table.shape[1]),np.int64)
        for axis in range(len(bundle[0][1])):
            indices=[t[2][axis] for t in bundle]
            cuts=np.cumsum([0]+[len(row) for row in indices[:-1]])
            idx=np.fromiter((t for row in indices for t in row),np.int64)
            scores+=np.minimum.reduceat(table[idx],cuts,axis=0)
        scores[np.arange(len(bundle)),[t[3] for t in bundle]]=1<<62
        dst[i:i+len(bundle)]=scores
    return dst


def mask(axis):
    return sum(1<<int(i) for i in axis)


def bits(z):
    while z:
        low=z&-z
        yield low.bit_length()-1
        z-=low


def code(cell):
    return [mask(row) for row in cell[1][:-1]]


def two_axis(cell):
    # Fix the smallest surplus axes, if any. At K=4 there can be at most one.
    _,axes,_,_=cell
    order=sorted(range(len(axes)),key=lambda i:(len(axes[i]),i))
    if len(axes)<3 or len(axes[order[-3]])==1:
        yield cell,order[-2],order[-1]
        return
    for x in product(*(axes[i] for i in order[:-2])):
        leaf=axes.copy()
        for i,t in zip(order,x):leaf[i]=[t]
        yield subset(cell,leaf),order[-2],order[-1]


def _passes(cell,edge,i,j):
    """Union of per-rival forbidden edges represented as row masks.
    For the forward sign return an intersection; for the reverse sign also
    return the first rival witnessing rejection (only for those entries).
    """
    _,axes,ids,m=cell
    fixed=[a[0] for t,a in enumerate(ids) if t not in (i,j)]
    left=edge[ids[i]]+edge[fixed].sum(axis=0)
    right=edge[ids[j]]
    invalid=(left.min(0)+right.min(0))<T
    possible=(left.max(0)+right.max(0))>=T
    possible[m]=False
    for r in np.flatnonzero(possible).tolist():
        if not invalid[r]:
            yield r,None
        else:
            a,b=left[:,r].tolist(),right[:,r].tolist()
            order=sorted(range(len(b)),key=b.__getitem__,reverse=True)
            hits=[0]*len(a)
            k=z=0
            for t in sorted(range(len(a)),key=a.__getitem__):
                while k<len(order) and b[order[k]]+a[t]>=T:
                    z|=1<<order[k]
                    k+=1
                hits[t]=z
            yield r,hits


def regions(cell,edge,reverse):
    """Emit a complete disjoint partition: positive, negative and undecided."""
    for block,i,j in two_axis(cell):
        _,axes,ids,m=block
        width=len(axes[i])
        universe=(1<<len(axes[j]))-1
        forward=[universe]*width
        # A direction with no possible hit kills the entire forward relation.
        used=0
        for r,hit in _passes(block,edge,i,j):
            used+=1
            if hit is not None:
                forward=[x&z for x,z in zip(forward,hit,strict=True)]
                if not any(forward):break
        if used<edge.shape[1]-1:
            forward=[0]*width
        remaining=[universe^x for x in forward]

        def rectangles(masks,verdict):
            eq=defaultdict(list)
            for k,word in enumerate(masks):
                if word:
                    eq[word].append(axes[i][k])
            for z,a in eq.items():
                coords=axes.copy()
                coords[i]=a
                coords[j]=[axes[j][s] for s in bits(z)]
                yield subset(block,coords),verdict
        yield from rectangles(forward,0)
        for rival,hits in _passes(block,reverse,i,j):
            if not any(remaining):break
            if hits is None:hits=[universe]*width
            require(not any(x&z for x,z in zip(forward,hits,strict=True)),"opposite signs")
            neg=[r&z for r,z in zip(remaining,hits,strict=True)]
            remaining=[r^z for r,z in zip(remaining,neg,strict=True)]
            yield from rectangles(neg,-1-rival)
        yield from rectangles(remaining,None)


def _rivals(cell,edge):
    _,_,ids,m=cell
    total=sum(edge[a].min(axis=0) for a in ids)
    total[m]=1<<62
    return np.flatnonzero(total<T).tolist()


def _children(cell):
    _,axes,ids,_=cell
    axis=max(range(len(axes)-1),key=lambda t:len(axes[t]))
    cut=len(axes[axis])//2
    require(cut>0,"singleton split")
    for opts in [axes[axis][:cut],axes[axis][cut:]]:
        x=axes.copy()
        x[axis]=opts
        yield subset(cell,x)


class Search:
    def __init__(self,w,edge,mode="adaptive"):
        self.edge=edge
        self.w=w
        self.mode=mode
        self._h=self._num=None
        self.stats=Counter()

    def resolve(self,cell):
        _,axes,ids,m=cell
        n=volume(axes)
        rivals=_rivals(cell,self.edge)
        require(rivals,"ambiguous rectangle has no unresolved rival")
        self.stats["refinement_nodes"]+=1
        self.stats["candidate_rivals"]+=len(rivals)
        if self._h is None:
            self._h=Bound(self.w)
            self._num=Numeric(self.w,bound=self._h)
        claims=self._h.prove(axes,rivals)
        rem=[t["rival"] for t in claims if t["weighted"]<=0]
        if not rem:
            self.stats["H_positive"]+=n
            yield [code(cell),"H",claims]
            return

        # Counter-certificate using one readout in the opposite direction.
        Y=self._h.envelope(axes)["y"]
        for rival in rem:
            D=len(Y)
            val=pair_bound(Y,self._h.U[rival],self._h.U[m],D-1)
            if val>0:
                self.stats["negative_prefix"]+=n
                yield [code(cell),"reverse",rival,val]
                return
        if self.mode!="half":
            self.stats["numeric_nodes"]+=1
            extra=self._num.prove(axes,rem)
            if all(item["accepted"] for item in extra):
                self.stats["N_positive"]+=n
                if n>1:self.stats["N_multi"]+=n
                yield [code(cell),"N",claims,extra]
                return
        if n==1:
            self.stats["unknown"]+=1
            yield [code(cell),"?"]
            return
        for sub in _children(cell):
            yield from self.resolve(sub)

    def solve(self,start,reverse):
        # Whole-positive and whole-negative cells are settled before sorting.
        t=perf_counter()
        lower=all_minima(start,self.edge)
        upper=all_minima(start,reverse)
        tags=[]
        for k,cell in enumerate(start):
            _,ax,_,m=cell
            n=volume(ax)
            upper[k,m]=-(1<<62)
            j=int(upper[k].argmax())
            if int(lower[k].min())>=T:
                require(upper[k,j]<T,"contradictory whole cell")
                tags.append(0)
                self.stats["F4_positive"]+=n
            elif upper[k,j]>=T:
                tags.append(-1-j)
                self.stats["negative_core"]+=n
            else:
                self.stats["mixed_cells"]+=1
                pieces=[]
                for sub,role in regions(cell,self.edge,reverse):
                    mass=volume(sub[1])
                    if role is None:
                        self.stats["band_inputs"]+=mass
                        self.stats["band_blocks"]+=1
                        pieces.extend(self.resolve(sub))
                    else:
                        self.stats["F4_positive" if role==0 else "negative_core"]+=mass
                        pieces.append([code(sub),role])
                tags.append(pieces)
        self.stats["cells"]=len(start)
        self.stats["elapsed"]=perf_counter()-t
        return tags
