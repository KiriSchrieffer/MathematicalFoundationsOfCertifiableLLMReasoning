"""Exact two-rival optimization by breakpoints; exhaustive oracle only in tests."""
from collections import Counter
from fractions import Fraction
from itertools import combinations,product
from random import Random
from . import finite


def _crossings(lines):
    yield 0,1
    yield 1,0
    for (a,b),(c,d) in combinations(lines,2):
        if (a-c)*(b-d)<0:
            x=Fraction(d-b,(a-b)-(c-d))
            yield x.numerator,x.denominator-x.numerator


def optimum(signal,steps,axis=None,t=None):
    """Min over p∈[0,1] of a weighted top-r cap; return exact value and prices."""
    n,m=finite.shape(signal)
    finite.require(m==2,"need two rivals")
    bumps=[]
    for i,row in enumerate(signal):
        u,v=map(min,zip(*row,strict=True))
        for a,b in ((row[t],) if i==axis else row):
            bumps.append((a-u,b-v))
    return min((Fraction(finite.upper(signal,steps,w,axis,t),sum(w)),w)
               for w in set(_crossings(bumps)))


def enumerate_fibers(signal,steps,axis,t):
    """Independent direct all-assignment oracle for small tables only."""
    keys=range(len(signal))
    result=set()
    for size in range(min(steps,len(signal))+1):
        for chosen in combinations(keys,size):
            slots=[((t,) if i==axis else range(len(signal[i]))) for i in chosen]
            for values in product(*slots):
                allowed=[list(range(len(row))) for row in signal]
                for i,a in zip(chosen,values):
                    allowed[i]=[a]
                pairs=[tuple(sum(signal[i][v][j] for i,v in enumerate(x))
                             for j in range(2)) for x in product(*allowed)]
                result.add(tuple(map(min,zip(*pairs,strict=True))))
    return sorted(result)


def envelope(pts):
    """Independent primal: optimize minimum of two components by mixing points."""
    best=max(min(y) for y in pts)
    for (a,b),(c,d) in combinations(pts,2):
        if (a-b)*(c-d)<0:
            p=Fraction(d-c,a-b-c+d)
            x=p*a+(1-p)*c
            finite.require(x==p*b+(1-p)*d,"equalization")
            best=max(x,best)
    return Fraction(best)


def test(ncases=300):
    rng=Random(17014)
    counts=Counter()
    for case in range(ncases):
        n=1+case%3
        signal=tuple(tuple((rng.randrange(-4,5),rng.randrange(-4,5)) for _ in range(rng.randint(1,3)))
                     for i in range(n))
        axis=rng.randrange(n) if case%4 else None
        labels=(None,) if axis is None else range(len(signal[axis]))
        for t in labels:
            for r in range(n+1):
                pts=enumerate_fibers(signal,r,axis,t)
                bound,w=optimum(signal,r,axis,t)
                truth=max(min(x) for x in pts)
                upper=min(max(a for a,b in pts),max(b for a,b in pts))
                finite.require(bound==envelope(pts),"wrong optimal two-rival mixture")
                finite.require(truth<=bound<=upper,"pricing inequalities")
                counts["trials"]+=1
                counts["strictly_better_than_single"]+=int(bound<upper)
                counts["genuinely_new_rejections"]+=int(bound<0<=upper)
                counts["missed_by_mixture"]+=int(truth<0<=bound)
                counts["points"]+=len(pts)
                if bound<0:
                    packet=((t,w,int(bound*sum(w))),)
                    blocked=None if axis is None else (t,)
                    finite.require(finite.verify(signal,r,0,axis,blocked,packet),"verification")
                    counts["checked_dual_certificates"]+=1
    return counts
