"""Exact column generation for the product-weighted multihead relaxation.

Input data are *proven* local real lower-bound coefficients in unscaled
units. All rationals must be int or Fraction. This module does not derive
such tables from a network. A separate checker validates the numerical LP
claim; its caller must also justify the table and the positive denominator
ranges for the particular graph.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod


@dataclass(frozen=True)
class Item:
    c: object
    h: tuple
    b: tuple


@dataclass(frozen=True)
class Instance:
    fixed: object
    axes: tuple
    den: tuple
    rho: tuple    # [position][head][low,high]
    mode: str="constant"


@dataclass(frozen=True)
class Point:
    options: tuple
    corner: tuple
    ends: tuple


@dataclass(frozen=True)
class Certificate:
    value: object
    multiplier: tuple
    support: tuple               # (probability, Point)
    iterations: int


def validate(c):
    def scalar(t):
        if type(t) not in (F,int):
            raise ValueError("non-rational number")
        return t
    H=len(c.den)
    if not (H and len(c.axes)==len(c.rho)>0 and c.mode in ("constant","cross")):
        raise ValueError("bad dimensions or mode")
    scalar(c.fixed)
    for a,b in c.den:
        if not 0<scalar(a)<=scalar(b):
            raise ValueError("bad denominator range")
    for axis,r in zip(c.axes,c.rho,strict=True):
        if not axis or len(r)!=H:
            raise ValueError("bad position")
        for lo,hi in r:
            if not 0<=scalar(lo)<=scalar(hi):
                raise ValueError("bad factors")
        for it in axis:
            scalar(it.c)
            if len(it.h)!=H or len(it.b)!=H:
                raise ValueError("bad option")
            for h,b in zip(it.h,it.b,strict=True):
                if scalar(h)<0:
                    raise ValueError("negative weight")
                scalar(b)
    return H


def dimension(c):
    H=len(c.den)
    return H if c.mode=="constant" else H*(1<<(H-1))


def index(c,d,h):
    if c.mode=="constant":
        return h
    slot=h
    for k,t in enumerate(d):
        if k!=h:
            slot=slot*2+t
    return slot


def _basis_values(c,d):
    vals=[F(c.den[k][bit]) for k,bit in enumerate(d)]
    D=prod(vals)
    return vals,D,[D/v for v in vals]


def plane(c,point):
    """The unpenalized intercept and the vector of moment residuals."""
    D,P,R=_basis_values(c,point.corner)
    coef=F(c.fixed)*P
    errors=[-x for x in D]
    for i,t in enumerate(point.options):
        term=c.axes[i][t]
        coef+=term.c*P
        for r,h in enumerate(term.h):
            coef+=h*term.b[r]*R[r]
            errors[r]+=h*c.rho[i][r][point.ends[r]]
    slopes=[F(0)]*dimension(c)
    for r,s in enumerate(errors):
        slopes[index(c,point.corner,r)]=s
    return coef,tuple(slopes)


def minimum(c,lam):
    """One most violated column. No enumeration of fibers or input tuples."""
    H=len(c.den)
    opt=None
    for d in product((0,1),repeat=H):
        D,P,R=_basis_values(c,d)
        k=[lam[index(c,d,h)] for h in range(H)]
        signs=tuple(int(x<0) for x in k)
        val=P*c.fixed-sum(x*y for x,y in zip(D,k,strict=True))
        choice=[]
        for i,axis in enumerate(c.axes):
            a,t=min((item.c*P+sum(item.h[h]*(item.b[h]*R[h]+k[h]*c.rho[i][h][signs[h]])
                                  for h in range(H)),t) for t,item in enumerate(axis))
            val+=a
            choice.append(t)
        if opt is None or val<opt[0]:
            opt=(val,Point(tuple(choice),d,signs))
    return opt


def _column(c,p):
    return (F(1),)+plane(c,p)[1]


def _independent(cols):
    """Return independent column IDs, pivot rows, and a dependency if any."""
    pivots=[]
    vectors=[]
    coeffs=[]
    dependency=None
    chosen=[]
    for j,col in enumerate(cols):
        v=list(col)
        z=[F(int(k==j)) for k in range(len(cols))]
        for row,t,a in zip(pivots,vectors,coeffs,strict=True):
            if v[row]:
                b=v[row]
                v=[x-b*y for x,y in zip(v,t)]
                z=[x-b*y for x,y in zip(z,a)]
        u=next((i for i,t in enumerate(v) if t),None)
        if u is None:
            dependency=z
            continue
        den=v[u]
        pivots.append(u)
        vectors.append([t/den for t in v])
        coeffs.append([t/den for t in z])
        chosen.append(j)
    return chosen,pivots,dependency


def _initial(c):
    """Construct a feasible corner mixture, then extend to a column basis."""
    H=len(c.den)
    xs=(0,)*len(c.axes)
    probs=[]
    for h,(a,b) in enumerate(c.den):
        l,r=(sum(axis[0].h[h]*c.rho[i][h][bit] for i,axis in enumerate(c.axes))
             for bit in (0,1))
        left,right=r-a,b-l
        if left<0 or right<0:
            raise ValueError("no consistency on the reference path")
        probs.append((F(right)/F(left+right),F(left)/F(left+right))
                     if left+right else (F(1),F(0)))
    initial={}
    for d in product((0,1),repeat=H):
        w=prod(probs[k][bit] for k,bit in enumerate(d))
        if w:
            initial[Point(xs,d,tuple(1-bit for bit in d))]=w
    while True:
        ids,rows,rel=_independent([_column(c,p) for p in initial])
        if rel is None:
            break
        theta=min(w/a for w,a in zip(initial.values(),rel,strict=True) if a>0)
        initial={p:w-a*theta for (p,w),a in zip(initial.items(),rel,strict=True) if w!=a*theta}
    base=list(initial)
    if len(base)==1+dimension(c):
        return base,rows
    # For fixed corner, first vary one option and then one common factor
    # endpoint. Every other column lies in the span by separate affinity.
    span=[_column(c,p) for p in base]
    words=[xs]+[xs[:i]+(k,)+xs[i+1:] for i,axis in enumerate(c.axes) for k in range(1,len(axis))]
    signs=[(0,)*H]+[tuple(int(j==k) for j in range(H)) for k in range(H)]
    for d in product((0,1),repeat=H):
        for s in signs:
            for x in words:
                p=Point(x,d,s)
                v=_column(c,p)
                _,new_rows,rel=_independent(span+[v])
                if rel is None:
                    span.append(v)
                    base.append(p)
                    rows=new_rows
                    if len(base)==1+dimension(c):
                        return base,rows
    return base,rows


def _inverse(cols):
    data=[[cols[j][i] for j in range(len(cols))]+[F(int(i==j)) for j in range(len(cols))]
          for i in range(len(cols))]
    for i in range(len(cols)):
        j=next(j for j in range(i,len(cols)) if data[j][i])
        data[i],data[j]=data[j],data[i]
        scale=data[i][i]
        data[i]=[v/scale for v in data[i]]
        for j,row in enumerate(data):
            if j!=i and row[i]:
                data[j]=[x-row[i]*y for x,y in zip(row,data[i])]
    return [r[len(cols):] for r in data]


def _dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def solve(c,max_steps=200):
    """Rational revised simplex with a lexicographic ratio test.

    Numerical authorities are the certificate verifier and the original
    coefficient proof. On iteration-cap exhaustion no certificate is returned.
    """
    validate(c)
    base,rows=_initial(c)
    if rows[0]!=0:
        raise ArithmeticError("mass pivot")
    def column(p):
        vals=_column(c,p)
        return tuple(vals[i] for i in rows)
    old=[column(p) for p in base]
    for step in range(max_steps):
        inv=_inverse([column(p) for p in base])
        probs=[v[0] for v in inv]
        if any(w<0 for w in probs):
            raise ArithmeticError("infeasible basis")
        prices=[F(0)]*(1+dimension(c))
        cost=[plane(c,p)[0] for p in base]
        for i,idx in enumerate(rows):
            prices[idx]=_dot(cost,[z[i] for z in inv])
        lambdas=tuple(-t for t in prices[1:])
        val,next_point=minimum(c,lambdas)
        if val==prices[0]:
            support=tuple((a,p) for a,p in zip(probs,base) if a)
            return Certificate(val,lambdas,support,step)
        if val>prices[0]:
            raise ArithmeticError("pricing inconsistency")
        incoming=column(next_point)
        def ratio(i,h):
            return (probs[i]/h,)+tuple(_dot(inv[i],v)/h for v in old)
        _,drop=min((ratio(i,h),i) for i,z in enumerate(inv) if (h:=_dot(z,incoming))>0)
        base[drop]=next_point
    raise ArithmeticError("unresolved exact simplex")
