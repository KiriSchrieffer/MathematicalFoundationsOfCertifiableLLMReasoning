"""Exact independent finite games and analytic bounds on original equal slices.

No import from the production game, oracle or predictor. The only imported
local functions implement rational logarithm intervals.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from itertools import combinations
from math import prod
from .local import check,K,T,log_bound


def parts(n,L):
    # Enumerate all ordered decompositions into 2 through L nonempty buckets.
    for m in range(2,min(n,L)+1):
        for points in combinations(range(1,n),m-1):
            yield tuple(y-x for x,y in zip((0,*points),(*points,n)))


@lru_cache(maxsize=256)
def options(shape,L):
    actions=set()
    for axis,v in enumerate(shape):
        def new(x):
            return tuple(sorted((x,*shape[:axis],*shape[axis+1:])))
        for sizes in parts(v,L):
            actions.add(tuple(sorted({(new(t),new(v-t)) for t in sizes})))
    return tuple(sorted(actions))


def optimum(shape,r,s,L,budgets,exact=False):
    @lru_cache(maxsize=40000)
    def cost(current,b):
        stop=sum(prod(x) for x in current)
        if exact and stop<s:
            return -1
        if stop<=s or b==0:
            return stop
        best=stop
        for i,node in enumerate(current):
            if i and current[i-1]==node:
                continue
            left=current[:i]+current[i+1:]
            for valid in options(node,L):
                worst=0
                for first,second in valid:
                    worst=max(worst,cost(tuple(sorted((*left,first))),b-1))
                    if len(current)<s:
                        worst=max(worst,cost(tuple(sorted((*left,first,second))),b-1))
                    if worst>=best:
                        break
                best=min(best,worst)
        return best
    results=[]
    for b in range(budgets+1):
        all_failed=cost((shape,)*r,b)
        arbitrary=max(cost((shape,)*i,b) for i in range(r+1))
        results.append((all_failed,arbitrary))
    count=cost.cache_info().currsize
    cost.cache_clear()
    return results,count


def ordered_bfs(r,s,L,D,budgets):
    # Each item is (remaining height, number of intact original children).
    # A live singleton has state (0,0). Follow the unfinished parent first.
    @lru_cache(maxsize=40000)
    def worst(state,b):
        if not state or not state[0][0] or not b:
            return sum(n*L**(h-1) if h else 1 for h,n in state)
        h,n=state[0]
        rest=state[1:]
        check(2<=n<=L and h>0,"bad BFS state")
        selected=(h-1,L if h>1 else 0)
        value=worst((*rest,selected),b-1)
        if len(state)<s:
            answer=((h,n-1),*rest,selected) if n>2 else (*rest,selected,selected)
            value=max(value,worst(answer,b-1))
        return value
    start=(D,L if D else 0)
    data=[max(worst((start,)*h,b) for h in range(r+1)) for b in range(budgets+1)]
    worst.cache_clear()
    return data


def lower(M,r,s,N,b,L):
    q,a=divmod(s,r)
    product=q**(q*(r-a))*(q+1)**((q+1)*a)
    check(M>=s and M**s*L**b*product >= (s*N)**s,("I6",M,r,s,N,b,L))
    z=F(b+r,s)
    low,high=[y*z for y in log_bound(F(L))]
    if high<=K:
        check(F(M,r*N)>=1-low/T,("linear",M,r,s,N,b,L))
        return "linear"
    check(low>=K,"unresolved threshold")
    check(log_bound(F(M,r*N)*T)[0]+low>=K,("exp",M,r,s,N,b,L))
    return "exponential"


def dyadic(N,r,s,b):
    budget=0
    depth=0
    while r*(1<<depth)<s:
        budget+=r*(1<<depth)
        depth+=1
    if b<=s-r:
        return r*N
    if b<=budget:
        return F((s+budget-b)*N,1<<depth)
    d,t=divmod(b-budget,s)
    return max(s,F((2*s-t)*N,1<<(1+depth+d)))


def check_levels(cost,r,s,L,D,b,trace):
    N=L**D
    for j in range(D+1):
        card=r*L**j
        before=card-r
        if b<=before:
            check(cost<=min(r*N,(s+before-b)*N//L**j),("early",r,s,L,D,b,j,cost))
            trace["early_levels"]+=1
        if b>=before:
            k,remainder=divmod(b-before,s)
            cap=s if j+k>=D else ((s-remainder)*L+remainder)*N//L**(j+k+1)
            check(cost<=cap,("late",r,s,L,D,b,j,cost,cap))
            trace["late_levels"]+=1
    if L==2:
        check(cost==dyadic(N,r,s,b),("binary",r,s,N,b,cost))
        trace["binary_equalities"]+=1


def tests():
    counter=Counter()
    worst={}
    witness={}
    shapes=[(2,(1,),0),(2,(2,),1),(2,(4,),2),(2,(8,),3),(2,(2,2),2),
            (2,(2,4),3),(2,(2,2,2),3),(2,(16,),4),
            (3,(3,),1),(3,(9,),2),(3,(3,3),2),
            (4,(4,),1),(4,(4,4),2),(5,(5,),1),
            (2,(3,5),None),(3,(4,5),None),(4,(6,),None),(6,(2,3),None)]
    for L,shape,D in shapes:
        N=prod(shape)
        for r in range(1,4 if N<=8 else 3 if N<=12 else 2):
            for s in range(r,min(5,r*N)+1):
                end=min(r*(N-1),s*(D or 4)+s)+1
                results,hits=optimum(shape,r,s,L,end)
                fixed,other=optimum(shape,r,s,L,end,True)
                for b,(f,g) in enumerate(fixed):
                    lower(f,r,s,N,b,L)
                    check(f<=results[b][0] and g<=results[b][1],"known count cannot hurt")
                    counter["exact_s"]+=1
                    counter["strict_if_exact"]+=int(f<results[b][0])
                counter["peak_states"]=max(counter["peak_states"],hits)
                if D is not None:
                    actual=ordered_bfs(r,s,L,D,end)
                for b,(v,w) in enumerate(results):
                    kind=lower(v,r,s,N,b,L)
                    counter[kind]+=1
                    counter["both_initial_rules"]+=1
                    check(v<=w<=r*N,"initial statuses")
                    if b<=s-r:
                        check(v==w==r*N,"blocked")
                    if D is not None:
                        check_levels(actual[b],r,s,L,D,b,counter)
                        check(actual[b]>=w,("algorithm beats optimum",v,w,actual[b]))
                        ratio=F(actual[b],v)
                        if L not in worst or ratio>worst[L]:
                            worst[L]=ratio
                            witness[L]=dict(shape=shape,r=r,s=s,b=b,online=actual[b],minimax=v)
                        check(ratio<=F(7,4) if L==2 else ratio<=F(4*L,5),
                              ("empirical ratio",L,r,s,b,ratio))
                        counter["bfs_stops"]+=1
    extra=Counter()
    # Larger heights, independent of the optimization recurrence.
    for r in (1,2,3):
        for s in range(r,8):
            for L in (2,3,4,5):
                D=3
                curve=ordered_bfs(r,s,L,D,s*D+3)
                for b,value in enumerate(curve):
                    check_levels(value,r,s,L,D,b,extra)
                extra["bfs_stops"]+=len(curve)
    return dict(counts=dict(counter),more_levels=dict(extra),
                largest_observed={str(L):dict(ratio=str(worst[L]),**witness[L]) for L in worst})


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    print(tests())
