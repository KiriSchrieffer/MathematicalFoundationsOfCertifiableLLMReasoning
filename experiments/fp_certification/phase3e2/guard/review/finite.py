"""Independent finite-horizon certificates on arbitrary integral signal tables.

Axes are arrays of token-vectors, one entry per *rival* (target removed).
The proposed frozen guard/solver.py does not invoke these research routines.
"""
from itertools import combinations


def require(condition,why):
    if not condition:
        raise ValueError(why)


def shape(signal):
    require(signal and all(row for row in signal),"missing axis")
    m=len(signal[0][0])
    require(m>0 and all(len(item)==m and all(type(v) is int for v in item)
                         for row in signal for item in row),"invalid integer table")
    return len(signal),m


def _settings(signal,steps,gate,axis,blocked):
    n,m=shape(signal)
    require(type(steps) is int and steps>=0 and type(gate) is int,"bound")
    if axis is None:
        require(blocked is None,"global certificate has no token list")
        return n,m,(None,)
    require(type(axis) is int and 0<=axis<n and blocked and
            all(type(t) is int and 0<=t<len(signal[axis]) for t in blocked) and
            len(set(blocked))==len(blocked),"invalid blocked tokens")
    return n,m,tuple(sorted(blocked))


def _average_sum(x,w):
    return sum(v*a for v,a in zip(x,w,strict=True))


def _prices(m,pairs):
    for j in range(m):
        yield tuple(int(j==i) for i in range(m))
    if pairs:
        for a,b in combinations(range(m),2):
            yield tuple(int(i in (a,b)) for i in range(m))


def upper(signal,steps,weight,axis=None,t=None):
    """Integer numerator, using the selected rival weights independently per token."""
    base=0
    values=[]
    for i,row in enumerate(signal):
        lows=tuple(map(min,zip(*row,strict=True)))
        a=_average_sum(lows,weight)
        choices=(row[t],) if i==axis else row
        b=max(_average_sum(x,weight) for x in choices)
        base+=a
        values.append(b-a)
    return base+sum(sorted(values,reverse=True)[:steps])


def certify(signal,steps,gate,axis=None,blocked=None,*,pairs=False,extra=()):
    """Return a complete finite-depth obstruction, or None if this test is weak."""
    n,m,tokens=_settings(signal,steps,gate,axis,blocked)
    for w in extra:
        require(len(w)==m and all(type(x) is int and x>=0 for x in w) and sum(w)>0,
                "invalid optional mixture")
    evidence=[]
    for t in tokens:
        def candidates():
            yield from _prices(m,pairs)
            yield from extra
        for w in candidates():
            val=upper(signal,steps,w,axis,t)
            if val<gate*sum(w):
                evidence.append((t,tuple(w),val))
                break
        else:
            return None
    return tuple(evidence)


def verify(signal,steps,gate,axis,blocked,evidence):
    """Recompute each cap with a separate finite dynamic program.

    This deliberately never sorts marginal gains or forms the token score
    offsets used by upper(). The inputs and token obligation are external.
    """
    n,m,tokens=_settings(signal,steps,gate,axis,blocked)
    require(type(evidence) is tuple and len(evidence)==len(tokens),"missing proof")
    for t,(token,w,claimed) in zip(tokens,evidence,strict=True):
        require(type(t) is type(token) and t==token and type(claimed) is int,"token")
        require(type(w) is tuple and len(w)==m and all(type(a) is int and a>=0 for a in w)
                and sum(w)>0,"bad rival weights")
        dp=[0]*(min(n,steps)+1)
        for i,row in enumerate(signal):
            not_fixed=sum(w[j]*min(item[j] for item in row) for j in range(m))
            indices=(token,) if i==axis else range(len(row))
            fixed=max(sum(w[j]*row[x][j] for j in range(m)) for x in indices)
            nxt=[x+not_fixed for x in dp]
            for b in range(1,len(nxt)):
                nxt[b]=max(nxt[b],dp[b-1]+fixed)
            dp=nxt
        require(dp[-1]==claimed and claimed<gate*sum(w),"false obstruction")
    return True


def examples():
    # All examples have signal threshold 0. They are integer-table cases.
    broader=(((4,),(0,),(-1,)),((0,),(-1,)),((0,),(-1,)))
    # Safe t=0. t=1 has a chance only if all three axes are fixed.
    pruned=certify(broader,2,0,0,(1,2))
    require(pruned is not None and verify(broader,2,0,0,(1,2),pruned),"finite relaxation")
    require(certify(broader,3,0,0,(1,2)) is None,"unbounded test too strong")
    require(upper(broader,3,(1,),0,1)==0,"strict gate at equality")

    distinct=(((4,4),(-1,1),(1,-1)),)
    sep=certify(distinct,1,0,0,(1,2))
    require(verify(distinct,1,0,0,(1,2),sep),"different rivals")
    require(not any(all(upper(distinct,1,w,0,t)<0 for t in (1,2))
                    for w in ((1,0),(0,1),(1,1))),"common rival")

    mixed=(((5,5),(0,0)),((-2,1),(1,-2)))
    require(certify(mixed,2,0,0,(1,)) is None,"should need a mixture")
    two=certify(mixed,2,0,0,(1,),pairs=True)
    require(verify(mixed,2,0,0,(1,),two),"two rivals")

    gap=(((5,5),(0,0)),((-1,1),(1,-1)))
    require(certify(gap,2,0,0,(1,),pairs=True) is None,"equality is not a barrier")
    for a,b in ((1,0),(0,1),(1,1),(2,9),(17,5)):
        require(upper(gap,2,(a,b),0,1)==abs(a-b),"unavoidable mixture slack")

    for bad in ((),pruned[:-1],pruned[::-1],((1,(0,),-1),pruned[1]),
              ((1,(-1,),-3),pruned[1]),((1,(1,),-2),pruned[1])):
        try:
            verify(broader,2,0,0,(1,2),bad)
        except ValueError:
            continue
        raise AssertionError("bad obstruction accepted")
    return dict(less_restrictive=pruned,distinct_rivals=sep,mixed_rival=two,
                boundary_case=0,mutations_rejected=6)
