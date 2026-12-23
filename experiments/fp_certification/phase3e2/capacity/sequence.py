"""Unknown stopping budget for certified positive boxes of nested rows."""
from fractions import Fraction
from heapq import heappush,heappop

from .frontier import _chains, _curve, _bits


def _stable_order(chain, selected):
    """Convert an ordered selection of anchors to disjoint positive witnesses."""
    size=len(chain)
    chosen=set()
    for h in selected:
        if not 0<=h<size or h in chosen:
            raise ValueError("invalid distinct anchor sequence")
        left=max((k for k in chosen if k<h),default=-1)
        right=min((k for k in chosen if k>h),default=size)
        previous=chain[left][0] if left>=0 else 0
        rows=sorted(t for _,group in chain[h:right] for t in group)
        columns=_bits(chain[h][0] & ~previous)
        chosen.add(h)
        yield rows,columns


def _gain(chain, cumulative, previous, h):
    size=len(chain)
    left=max((i for i in previous if i<h),default=-1)
    right=min((i for i in previous if i>h),default=size)
    cols=(chain[h][0] & ~(chain[left][0] if left>=0 else 0)).bit_count()
    return (cumulative[right]-cumulative[h])*cols


def _solve_order(chain,limit):
    """Exact dynamic program for small frontiers, otherwise full greedy."""
    n=len(chain)
    curve,_=_curve(chain,n)
    x=[0]
    for _,owners in chain:
        x.append(x[-1]+len(owners))
    if any(a+c>2*b for a,b,c in zip(curve,curve[1:],curve[2:])):
        raise ArithmeticError("nonconcave chain")
    greedy=[]
    active=set(range(n))
    value=0
    yields=[0]
    while active:
        gain,_,j=max((_gain(chain,x,greedy,h),-h,h) for h in active)
        greedy.append(j)
        active.remove(j)
        value+=gain
        yields.append(value)
        if 4*value < 3*curve[len(greedy)]:
            raise ArithmeticError("greedy coverage below 3/4")
    best=greedy
    if n<=limit:
        volumes=[0]*(1<<n)
        optimal=[Fraction(1)]*(1<<n)
        last=[-1]*(1<<n)
        for mask in range(1,1<<n):
            indices=_bits(mask)
            h=indices[-1]
            volumes[mask]=volumes[mask^(1<<h)]+_gain(chain,x,indices[:-1],h)
            best_prior=max(indices,key=lambda i:optimal[mask^(1<<i)])
            last[mask]=best_prior
            optimal[mask]=min(optimal[mask^(1<<best_prior)],Fraction(volumes[mask],curve[len(indices)]))
        order=[]
        state=(1<<n)-1
        while state:
            k=last[state]
            state ^= 1<<k
            order.append(k)
        best=order[::-1]
    offered=[]
    value=0
    for i,(us,vs) in enumerate(_stable_order(chain,best),1):
        value+=len(us)*len(vs)
        offered.append((curve[i]-curve[i-1],us,vs))
        if not curve[i]>=value>=Fraction(3,4)*curve[i]:
            raise ArithmeticError("invalid prefix value")
        if n<=min(limit,3) and 10000*value < 9009*curve[i]:
            raise ArithmeticError("invalid three-corner value")
    return curve,offered,yields


def stream(rows,limit=12):
    """Generate a prefix plan. Dictionaries are indexed by row-neighborhood masks.

    Chosen rectangles never overlap. 'optimal_curve' is chain-confined,
    and is unrestricted only on Ferrers data. No information about F0.
    """
    if type(limit) is not int or not 0<=limit<=18:
        raise ValueError("limit outside safe exact search range")
    chains=_chains(rows)
    queue=[]
    plans=[]
    for i,c in enumerate(chains):
        curve,chosen,_=_solve_order(c,limit)
        plans.append(chosen)
        heappush(queue,(-curve[1],i,0))
    boxes=[]
    opt=[0]
    value=[0]
    while queue:
        neg,i,j=heappop(queue)
        plan=plans[i]
        _,us,vs=plan[j]
        opt.append(opt[-1]-neg)
        boxes.append([us,vs])
        value.append(value[-1]+len(us)*len(vs))
        if j+1<len(plan):
            heappush(queue,(-plan[j+1][0],i,j+1))
    return dict(positive=boxes,optimal_curve=opt,covered=value,
                all_orders_exact=all(len(c)<=limit for c in chains),
                prefix_perfect=opt==value)
