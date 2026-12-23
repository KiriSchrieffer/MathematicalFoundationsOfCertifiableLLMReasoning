"""All permutations, all contiguous cut sets, all feasible words on tiny alphabets."""
from itertools import combinations,permutations
from functools import lru_cache
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
from .graph import synthesize
from ..pipeline import require,wire,write,ROOT
from ..scale.rankdp import curve,lift,ranges


def hits(order,excluded):
    rank={x:i for i,x in enumerate(order)}
    result=(1<<len(order))-1
    for support in excluded:
        bad=max(rank[t] for t in range(len(order)) if support>>t&1)
        result&=~(1<<bad)
    return result


@lru_cache(None)
def direct(m,n,h):
    # Enumerate all allowed partitions, including those that leave
    # adjacent separately certified runs. No prescribed witness order.
    best=[0]*m
    for cuts in range(1<<(m-1)):
        bounds=[0]+[a for a in range(1,m) if cuts>>(a-1)&1]+[m]
        val=0
        for s,t in zip(bounds,bounds[1:]):
            mask=(1<<t)-(1<<s)
            if h&mask==mask:val+=t**n-s**n
        best[cuts.bit_count()]=max(best[cuts.bit_count()],val)
    return tuple(best)


@lru_cache(None)
def positions(m,n,p):
    w=[i**n-(i-1)**n for i in range(1,m+1)]
    result=curve(p,w)
    feasible=[0]*m
    for mask in range(1<<m):
        if any((mask>>(r-1)).bit_count()>sum(x>=r for x in p) for r in range(1,m+1)):
            continue
        score=sum(x for r,x in enumerate(w) if mask>>r&1)
        price=sum(1 for r in range(m-1) if ((mask>>r)^(mask>>(r+1)))&1)
        for b in range(price,m):feasible[b]=max(feasible[b],score)
    require(feasible==[v[0] for v in result],"DP mismatch")
    return result


def validate(m,n):
    supports=[i for i in range(1,1<<m) if i.bit_count()<=n]
    orders=list(permutations(range(m)))
    total=Counter()
    for mask in range(1<<len(supports)):
        E={x for i,x in enumerate(supports) if mask>>i&1}
        upper,chain,candidate=synthesize(m,n,E)
        A=[t for t in range(m) if (1<<t) not in E]
        B=set(range(m))-set(A)
        deg=sorted(sum((1<<t)+(1<<b) not in E for b in B) for t in A)
        caps=tuple(i+y for i,y in enumerate(deg,1))
        bound=positions(m,n,caps)
        require(upper==bound[-1][0],"uncut upper bound")
        actual=[0]*m
        for order in orders:
            word=hits(order,E)
            agg=direct(m,n,word)
            for j,val in enumerate(agg):actual[j]=max(actual[j],val)
        base=hits(candidate,E)
        p=tuple(i for i in range(1,m+1) if base>>(i-1)&1)
        low=positions(m,n,p)
        tight=actual[-1]==upper
        require(tight==(p==caps),"full equality")
        for b,(L,U,Y) in enumerate(zip(low,bound,actual,strict=True)):
            val,selection,spent=L
            scheme=lift(candidate,p,selection)
            got=hits(scheme,E)
            require(selection&got==selection and spent<=b and
                    len(list(ranges(selection,m)))==spent+1,"bad construction")
            require(val<=Y<=U[0] and (not tight or val==Y==U[0]),"joint bracket")
            total["certified_budgets"]+=int(val==U[0])
            total["budget_points"]+=1
        total["masks"]+=1
        total["all_budgets_if_tight"]+=int(tight)
        total["full_candidate_saved_cuts"]+=int(min(i for i,x in enumerate(low) if x[0]==low[-1][0])
                           <min(i for i,x in enumerate(direct(m,n,base)) if x==low[-1][0]))
    return dict(m=m,n=n,**dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    data=[validate(m,n) for m,n in [(1,2),(2,2),(3,2),(4,2),(4,3),(4,4)]]
    result=dict(data=data,source=sha256(Path(__file__).read_bytes()).hexdigest())
    if args.save:write(ROOT/"results/chain.json",wire(result))
    print(data)
