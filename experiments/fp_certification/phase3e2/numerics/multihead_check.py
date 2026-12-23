"""Verifier for exact product-weighted multihead LP witnesses.

No optimizer imports, no floating arithmetic, no basis reconstruction.
The instance is external and must have a separate graph-level justification.
"""
from fractions import Fraction
from itertools import product
from math import prod


def need(flag):
    if not flag:
        raise ValueError("invalid multihead certificate")


def exact(x):
    need(type(x) in (int,Fraction))
    return Fraction(x)


def check(instance,proof):
    H=len(instance.den)
    need(H>0 and instance.mode in ("constant","cross") and instance.axes and
         len(instance.rho)==len(instance.axes))
    for lo,hi in instance.den:
        need(0<exact(lo)<=exact(hi))
    for row,factors in zip(instance.axes,instance.rho,strict=True):
        need(row and len(factors)==H)
        for a,b in factors:
            need(0<=exact(a)<=exact(b))
        for p in row:
            exact(p.c)
            need(len(p.h)==len(p.b)==H)
            for h,b in zip(p.h,p.b,strict=True):
                need(exact(h)>=0)
                exact(b)
    dimensions=H*(1 if instance.mode=="constant" else 2**(H-1))
    z=exact(proof.value)
    price=list(map(exact,proof.multiplier))
    need(len(price)==dimensions and 0<len(proof.support)<=1+dimensions)

    def indices(bits):
        if instance.mode=="constant":
            return list(range(H))
        return [j*2**(H-1)+sum(b*2**k for k,b in
                enumerate(reversed(bits[:j]+bits[j+1:]))) for j in range(H)]

    # Direct min over each corner, eliminate each axis by comparing ALL
    # options. Use min(price*rho_low,price*rho_high), never a sign shortcut.
    for bits in product((0,1),repeat=H):
        d=[instance.den[j][bit] for j,bit in enumerate(bits)]
        mass=prod(d)
        minus=[prod(a for k,a in enumerate(d) if k!=j) for j in range(H)]
        lam=[price[k] for k in indices(bits)]
        cost=exact(instance.fixed)*mass-sum(a*b for a,b in zip(d,lam))
        for r,factor in zip(instance.axes,instance.rho,strict=True):
            options=[]
            for t in r:
                direct=sum(b*h*m for b,h,m in zip(t.b,t.h,minus,strict=True))
                correction=sum(h*min(g*l,g*u) for h,g,(l,u) in zip(t.h,lam,factor,strict=True))
                options.append(mass*t.c+direct+correction)
            cost+=min(options)
        need(cost>=z)

    # Any probability mixture with zero moments gives an upper bound on
    # the optimum of the LP relaxation. It is not an upper certificate for
    # the original model or the pathwise minimum.
    moments=[0]*dimensions
    total=estimate=0
    for weight,point in proof.support:
        p=exact(weight)
        need(0<p<=1 and len(point.options)==len(instance.axes) and
             len(point.corner)==len(point.ends)==H)
        need(all(type(v) is int and v in (0,1) for v in (*point.corner,*point.ends)))
        need(all(type(t) is int and 0<=t<len(r) for r,t in zip(instance.axes,point.options)))
        chosen=[r[t] for r,t in zip(instance.axes,point.options)]
        den=[r[t] for r,t in zip(instance.den,point.corner)]
        coeff=instance.fixed+sum(v.c for v in chosen)
        for j,row in enumerate(indices(point.corner)):
            a=sum(item.h[j]*fac[j][point.ends[j]] for item,fac in zip(chosen,instance.rho))
            b=sum(item.h[j]*item.b[j] for item in chosen)
            moments[row]+=p*(a-den[j])
            coeff+=exact(b)/den[j]
        total+=p
        estimate+=p*prod(den)*coeff
    need(total==1 and estimate==z and not any(moments))
    return True
