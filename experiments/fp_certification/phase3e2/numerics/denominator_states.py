"""All rounded-probability vectors over a positive denominator interval.

All h, d and probabilities are in binary32 grid units. d can be rational.
This module does not read logits, models, input identifiers or labels.
"""
from fractions import Fraction as F
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require

I=fp.ONE
U=1<<24


def limits(h):
    """Fixed-h left-fold error envelope, containing both RN sum and exact sum."""
    k=len(h)
    require(2<=k<=32 and all(type(t) is int and 0<=t<=I and fp.rn(t)==t for t in h)
            and max(h)==I,"invalid fixed exponentials")
    def bound(a):
        return sum(t*F(a,U)**(k-max(i,1)) for i,t in enumerate(h))
    return max(F(I),bound(U-1)),min(F(k*I),bound(U+1))


def probabilities(h,d):
    d=F(d)
    return tuple(fp.rn(x*I*d.denominator,d.numerator) for x in h)


def candidates(h):
    """A rational representative of each distinct reachable vector in [lo,hi].

    Each adjacent-float midpoint is tested separately to include tie states.
    No combinatorial product of per-coordinate choices is formed.
    """
    lo,hi=limits(h)
    boundaries={lo,hi}
    for t,start,stop in zip(h,probabilities(h,hi),probabilities(h,lo),strict=True):
        if not t:
            continue
        p=start
        while p<stop:
            nxt=p+(1<<max(0,p.bit_length()-24))
            knot=F(2*t*I,p+nxt)
            require(lo<=knot<=hi,"outside plateau break")
            boundaries.add(knot)
            p=nxt
        require(p==stop,"frequency sweep")
    require(len(boundaries)<=len(h)*(2*len(h)-1)+2,"knot count")
    ordered=sorted(boundaries)
    probes=ordered+[(a+b)/2 for a,b in zip(ordered,ordered[1:])]
    out={}
    for d in sorted(probes):
        out.setdefault(probabilities(h,d),d)
    return tuple(out.items())
