"""Independent deterministic finite games for paid class hints and threshold bounds."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as Q
from itertools import combinations
from math import prod
from pathlib import Path
import json
from review import check


@lru_cache(None)
def moves(node,L):
    ans=set()
    for axis,n in enumerate(node):
        fixed=node[:axis]+node[axis+1:]
        def resize(k):
            return tuple(sorted((*fixed,k))) if k>1 else fixed
        for parts in range(2,min(L,n)+1):
            for cuts in combinations(range(1,n),parts-1):
                sizes=set(v-u for u,v in zip((0,*cuts),(*cuts,n)))
                ans.add(tuple(sorted((resize(k),resize(n-k)) for k in sizes)))
    return tuple(sorted(ans))


@lru_cache(None)
def potential(node,L,t):
    ans=0
    for choices in moves(node,L):
        if all(prod(y)>=t for x,y in choices):
            ans=max(ans,1+min(potential(x,L,t)+potential(y,L,t) for x,y in choices))
    return ans


def test(a,r,L,s,stats):
    R=prod(a)*r
    c=L-1
    @lru_cache(maxsize=20000)
    def game(forest,b):
        if not b or not any(forest):
            return 0
        best=0
        for i,node in enumerate(forest):
            if i>0 and node==forest[i-1]:
                continue
            rest=forest[:i]+forest[i+1:]
            for choice in moves(node,L):
                worst=R
                for x,y in choice:
                    worst=min(worst,prod(y)+game(tuple(sorted((*rest,x))),b-1))
                    if len(forest)<s:
                        worst=min(worst,game(tuple(sorted((*rest,x,y))),b-1))
                    if worst<=best:
                        break
                best=max(best,worst)
        return best
    target=max([0]+[t for t in range(1,prod(a)+1) if r*potential(a,L,t)>s-r])
    acc=Q(0)
    for b in range(R-r+2):
        e=max(0,b+r-s)
        if e>0:
            acc+=max(c*(1-acc),Q(c,c+1))/(s+c)
        opt=min((r-k)*prod(a)+game((a,)*k,b) for k in range(r+1))
        if e==1:
            check(opt==target,("I5",a,L,r,s,b,opt,target))
            stats["first"]+=1
        check(opt<=min(R-s,e*target,R*acc),("envelope",a,L,r,s,b,opt,target,acc))
        stats["points"]+=1
        stats["positive"]+=int(opt>0)
        stats["geometry_active"]+=int(e*target<min(R-s,R*acc))
        stats["growth_active"]+=int(R*acc<min(R-s,e*target))
    stats["memo_sum"]+=game.cache_info().misses
    game.cache_clear()


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    all_counts={}
    for L in (2,3,4,5,7,12):
        stats=Counter()
        for a in [(n,) for n in range(2,13)]+[(2,3),(3,3),(3,4),(2,5),(2,2,3)]:
            for r in (1,2) if prod(a)<=7 else (1,):
                for s in range(r,min(prod(a)*r,5)+1):
                    test(a,r,L,s,stats)
        all_counts[L]=dict(stats)
    payload=json.dumps(all_counts,indent=2,sort_keys=True)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
