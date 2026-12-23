"""One-dimensional denominator consistency dual, with rational witnesses.

Each axis is a list of (h, b, c), in common integer units for h and D,
and common units for b, c, alpha. Ends are nonnegative integers over
'scale'. The numerator objective is D*alpha + sum(h*b + D*c).
"""
from collections import defaultdict
from fractions import Fraction
from dataclasses import dataclass


@dataclass(frozen=True)
class Dual:
    value: Fraction
    multiplier: Fraction
    support: int


def hull(lines):
    """Minimum of affine functions on R, as (left, slope, intercept)."""
    by_slope={}
    for m,c in lines:
        if m not in by_slope or c < by_slope[m]:
            by_slope[m]=c
    chain=[]
    for slope in sorted(by_slope,reverse=True):
        intercept=by_slope[slope]
        while chain:
            start,m,c=chain[-1]
            crossing=Fraction(intercept-c,m-slope)
            if start is None or crossing>start:
                break
            chain.pop()
        chain.append((crossing if chain else None,slope,intercept))
    if not chain:
        raise ValueError("empty hull")
    return chain


def _sum_hulls(groups):
    events=defaultdict(lambda: [0,0])
    m=c=0
    for lines in groups:
        chain=hull(lines)
        _,prev_m,prev_c=chain[0]
        m+=prev_m
        c+=prev_c
        for left,slope,intercept in chain[1:]:
            events[left][0]+=slope-prev_m
            events[left][1]+=intercept-prev_c
            prev_m,prev_c=slope,intercept
    yield m,c
    for left in sorted(events):
        dm,dc=events[left]
        m+=dm
        c+=dc
        yield m,c


def solve(axes, alpha, dmin, dmax, ends, scale):
    """Compute the exact dual optimum without enumerating input tuples."""
    if not axes or not 0<dmin<=dmax or scale<=0:
        raise ValueError("bad model")
    if len(ends)!=len(axes) or any(not 0<lo<=hi for lo,hi in ends):
        raise ValueError("bad denominator endpoints")
    if any(h<0 for choices in axes for h,b,c in choices):
        raise ValueError("negative softmax weight")
    joint=[]
    # The extremal all-low and all-high denominator trajectories suffice
    # because at this multiplier every h has the same derivative sign.
    for denominator in (dmin,dmax):
        for corner in (0,1):
            groups=([ (h*end[corner],(h*b+denominator*c)*scale)
                      for h,b,c in choices] for choices,end in zip(axes,ends,strict=True))
            joint.extend((m-denominator*scale,c+denominator*alpha*scale)
                         for m,c in _sum_hulls(groups))
    chain=hull(joint)
    if chain[0][1]<0 or chain[-1][1]>0:
        raise ValueError("inconsistent denominator bounds")
    for left,m,c in chain:
        if m<=0:
            lam=left if left is not None else Fraction(0)
            if left is None and len(chain)>1:
                lam=min(lam,chain[1][0])
            return Dual(Fraction(m*lam+c,scale),lam,len(chain))
    raise ArithmeticError("no optimum")
