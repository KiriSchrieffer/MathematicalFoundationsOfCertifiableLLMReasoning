"""Disjoint, label-free refinements of the out partition."""
from math import comb
from .domains import groups, size


def rows(seed, part):
    if part != "refine":
        return [(*g, -1, -1) for g in groups(seed, part)]
    result = []
    for q,m,n,S,mode in groups(seed, "out"):
        if n == 0:
            result.append((q,m,n,S,mode,-1,0))
            continue
        total = 0
        for cut in range(m):
            sub = (cut+1)**n - cut**n
            if cut in S:
                nlow = sum(t <= cut for t in S)
                sub -= nlow**n - (nlow-1)**n
            if sub:
                for pattern in range(8):
                    if pattern.bit_count() == n:
                        result.append((q,m,n,S,mode,cut,pattern))
                        total += sub
        if total != size((q,m,n,S,mode)):
            raise ArithmeticError("bad refinement population")
    return result


def cardinality(g):
    q,m,n,S,mode,cut,pattern = g
    if pattern < 0:
        return size(g[:5])
    if n == 0:
        return 1
    nlow = sum(t <= cut for t in S)
    return ((cut+1)**n - cut**n -
            (nlow**n - (nlow-1)**n if cut in S else 0))
