"""A threshold envelope that neither materializes nor scans each atom."""
from bisect import bisect_left
from .frontier import _int


def _curve(starts, n, budget):
    """Maximal interval-stabbing coverage of nested suffixes, using corner counts."""
    weights={}
    for s in starts:
        if s<n:
            weights[s]=weights.get(s,0)+1
    x=sorted(weights)+[n]
    y=[0]
    for edge in x[:-1]:
        y.append(y[-1]+weights[edge])
    count=len(x)-1
    k=count if budget is None else min(count,budget)
    prev=[0]*(count+1)
    result=[0]
    for _ in range(k):
        best=prev.copy()
        for stop in range(1,count+1):
            best[stop]=max(best[stop],max(prev[start]+(x[stop]-x[start])*y[start+1]
                                          for start in range(stop)))
        prev=best
        result.append(best[-1])
    return result


def envelope(A,B,threshold=16,order=None,budget=None):
    left=[tuple(map(_int,row)) for row in A]
    right=[tuple(map(_int,row)) for row in B]
    threshold=_int(threshold)
    if not left or not right or not left[0] or any(len(x)!=len(left[0]) for x in (*left,*right)):
        raise ValueError("bad table")
    if budget is not None:
        budget=_int(budget)
        if budget<0:
            raise ValueError("negative budget")
    n=len(left)
    d=len(left[0])
    worst=None
    if order is None:
        worst=min(range(d),key=lambda k:min(row[k] for row in left)+min(row[k] for row in right))
        order=sorted(range(n),key=lambda i:left[i][worst])
    else:
        order=list(map(_int,order))
        if sorted(order)!=list(range(n)):
            raise ValueError("invalid permutation")
    low=[0]*len(right)
    high=low.copy()
    worst_reversal=0
    active=0
    for k in range(d):
        col=[left[i][k] for i in order]
        if min(col)+min(row[k] for row in right)>=threshold:
            continue
        active+=1
        lower=col.copy()
        upper=col.copy()
        for i in range(n-2,-1,-1):
            lower[i]=min(col[i],lower[i+1])
        for i in range(1,n):
            upper[i]=max(col[i],upper[i-1])
        worst_reversal=max(worst_reversal,max(u-l for l,u in zip(lower,upper,strict=True)))
        for c,row in enumerate(right):
            low[c]=max(low[c],bisect_left(lower,threshold-row[k]))
            high[c]=max(high[c],bisect_left(upper,threshold-row[k]))
    lo=_curve(low,n,budget)
    hi=_curve(high,n,budget)
    end=max(len(lo),len(hi))
    lo.extend([lo[-1]]*(end-len(lo)))
    hi.extend([hi[-1]]*(end-len(hi)))
    gap=sum(a-b for a,b in zip(low,high,strict=True))
    # A small atom-level ambiguity can affect an entire selected strip. The
    # k-strip charge is the largest possible transferred loss for common anchors.
    event={}
    for a,b in zip(low,high,strict=True):
        event[b]=event.get(b,0)+1
        event[a]=event.get(a,0)-1
    corners=[];level=0;largest=0
    for h in sorted(event):
        level+=event[h]
        if level>largest:
            corners.extend([h]*(level-largest))
            largest=level
    damage=_curve(corners,n,budget)
    damage.extend([damage[-1]]*(end-len(damage)))
    if any(not 0<=b-a<=w for a,b,w in zip(lo,hi,damage,strict=True)):
        raise ArithmeticError("invalid sandwich")
    return dict(order=order,weakest=worst,active=active,inner_starts=low,outer_starts=high,
                lower=lo,upper=hi,damage=damage,uncertain=gap,max_inversion=worst_reversal,
                support_lower=sum(n-x for x in low),support_upper=sum(n-x for x in high))
