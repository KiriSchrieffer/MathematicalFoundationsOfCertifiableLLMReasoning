"""Candidate lower sets in a single product. No call to any logit simulator."""
from math import prod
from fractions import Fraction
from ..numerics import signed
from ..pipeline import require
from ...phase3c import arithmetic as fp

I=fp.ONE


def corners(base,ctx,j,lam=None):
    info=ctx["info"]
    rows,a=signed.terms(base,ctx,j)
    if lam is None:
        lam=signed.dual.solve(rows,a,info["dmin"],info["dmax"],base.ends,base.scale).multiplier
    ends=base.ends
    turns=[]
    scale=base.scale*lam.denominator
    for val in (info["dmin"],info["dmax"]):
        s=int(scale*(val*(a-lam)))
        t=[]
        for i,line in enumerate(rows):
            # All h nonnegative. The same sign of lam picks the adverse end in every row.
            v=ends[i][int(lam<0)]
            t.append([(h*b+val*c)*scale+h*lam.numerator*v for h,b,c in line])
        turns.append((s,t))
    return lam,turns


def candidates(axes,turns,budget):
    """All nonpositive states of either scenario, in a common recursive scan."""
    n=len(axes)
    suffix=[]
    for _,matrix in turns:
        a=[0]*(n+1)
        for i in reversed(range(n)):a[i]=a[i+1]+min(matrix[i])
        suffix.append(a)
    partial=[]
    calls=0
    omitted=0
    footprint=[prod(map(len,axes[i:])) for i in range(n+1)]
    def visit(i,prefix,totals):
        nonlocal calls,omitted
        calls+=1
        if all(total+v[i]>0 for total,v in zip(totals,suffix,strict=True)):
            omitted+=footprint[i]
        elif i==n:
            partial.append(prefix)
        else:
            for index,token in enumerate(axes[i]):
                visit(i+1,prefix+(token,),[u+t[i][index] for u,(_,t) in zip(totals,turns,strict=True)])
                if len(partial)>budget:break
    visit(0,(),[x for x,_ in turns])
    if len(partial)>budget:return None,calls
    require(omitted+len(partial)==footprint[0],"incomplete coverage")
    return partial,calls


def activate(base,ctx,x):
    a=ctx["axes"]
    h=ctx["info"]["h"]
    selected=[r[ax.index(t)] for r,ax,t in zip(h,a,x,strict=True)]
    D=0
    for v in selected:D=fp.rn(D+v)
    p=[fp.rn(v*I,D) for v in selected]
    return fp.linear(p,[base.v[i][t] for i,t in enumerate(x)])
