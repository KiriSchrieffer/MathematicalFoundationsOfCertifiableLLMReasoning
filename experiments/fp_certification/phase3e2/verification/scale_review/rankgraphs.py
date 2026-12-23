"""Independent finite checks of rank-order constraints and the two reductions."""
from functools import lru_cache
from itertools import combinations,permutations,product
from collections import Counter
from math import factorial
from .schedules import require


def weight(rank,n):return rank**n-(rank-1)**n


def may(t,earlier,bad):
    return all(not (t in edge and edge<=(earlier|{t})) for edge in bad)


def value(order,n,bad):
    previous=set()
    total=0
    for j,t in enumerate(order,1):
        total+=weight(j,n)*may(t,previous,bad)
        previous.add(t)
    return total


def exact(m,n,bad):
    @lru_cache(None)
    def rec(T):
        if not T:return 0
        return max(rec(T-{i})+weight(len(T),n)*may(i,T-{i},bad) for i in T)
    return rec(frozenset(range(m)))


def chain(m,n,bad):
    A=[i for i in range(m) if frozenset({i}) not in bad]
    B=set(range(m))-set(A)
    compat={a:{b for b in B if frozenset({a,b}) not in bad} for a in A}
    A.sort(key=lambda a:len(compat[a]))
    bound=sum(weight(i+len(compat[a]),n) for i,a in enumerate(A,1))
    seq=[]
    seen=set()
    for a in A:
        if not seen<=compat[a]:return bound,False
        seq+=sorted(compat[a]-seen)+[a]
        seen=compat[a]
    seq+=sorted(B-seen)
    return bound,value(seq,n,bad)==bound


def enumerate_chains():
    summaries={}
    for n in (2,3,4):
        totals=Counter()
        for m in range(1,5):
            universe=tuple(range(m))
            edges=[frozenset(s) for k in range(1,min(m,n)+1) for s in combinations(universe,k)]
            orders=list(permutations(universe))
            # For every edge and order store the final rank, independently of the DP.
            bits=[[1<<(max(order.index(x) for x in edge)) for edge in edges] for order in orders]
            lookup=[sum(weight(i+1,n) for i in range(m) if not flags>>i&1) for flags in range(1<<m)]
            for mask in range(1<<len(edges)):
                bad=[e for j,e in enumerate(edges) if mask>>j&1]
                candidates=[]
                for links in bits:
                    blocked=0
                    for j,k in enumerate(links):
                        if mask>>j&1:blocked|=k
                    candidates.append(lookup[blocked])
                optimum=max(candidates)
                upper,equal=chain(m,n,bad)
                require(exact(m,n,bad)==optimum<=upper and (optimum==upper)==equal,"chain/DP")
                totals["families"]+=1
                totals["orders"]+=len(orders)
                totals["exact"]+=int(equal)
        summaries[n]=dict(totals)
    return summaries


def simple(n):
    edges=list(combinations(range(n),2))
    for mask in range(1<<len(edges)):
        yield [e for j,e in enumerate(edges) if mask>>j&1]


def blockers(n,edges):
    """Initial n vertices followed by looped vertices with these incident sets."""
    degree=[0]*n
    masks=[]
    for x,y in edges:
        degree[x]+=1
        degree[y]+=1
        masks+= [(x,y),(x,y)]
    D=max(degree)
    masks.extend((i,) for i in range(n) for _ in range(D-degree[i]))
    require(len(masks)==n*D,"degree balancing")
    return masks


def conflicts(n,masks):
    return [frozenset({n+i}) for i in range(len(masks))]+[
        frozenset({v,n+i}) for i,items in enumerate(masks) for v in items]


def arrangement(order,edges):
    return sum(abs(order.index(x)-order.index(y)) for x,y in edges)


def reward(n,masks,order):
    # Output each looped symbol just after its last required vertex.
    seen=set()
    expanded=[]
    for x in order:
        seen.add(x)
        expanded.append(x)
        expanded.extend(i+n for i,a in enumerate(masks) if x in a and seen.issuperset(a))
    require(len(set(expanded))==len(expanded)==n+len(masks),"premature build")
    return sum(2*i-1 for i,x in enumerate(expanded,1) if x<n)


def paired(n,edges):
    """Two disjoint copies, a heavy matching, and two directed copies per original edge."""
    h=1+2*len(edges)*(2*n-1)
    out=[(j,n+j) for j in range(n) for _ in range(h)]
    for u,v in edges:out.extend(((u,n+v),(v,n+u)))
    return h,out


def reductions():
    totals=Counter()
    for n in range(1,6):
        for edges in simple(n):
            masks=blockers(n,edges)
            bad=conflicts(n,masks)
            m=n+len(masks)
            D=len(masks)//n
            best=-1
            for order in permutations(range(n)):
                score=reward(n,masks,order)
                predicted=n*n+2*n*len(masks)-D*n*(n+1)-2*arrangement(order,edges)
                require(score==predicted,"MinLA identity")
                best=max(score,best)
                totals["core_orders"]+=1
            if m<=10:
                require(best==exact(m,2,bad),"unrestricted rank optimum")
                totals["full_graph_dp"]+=1
            if n<=3:
                h,expanded=paired(n,edges)
                mla=min(arrangement(order,edges) for order in permutations(range(n)))
                expected=n*h+4*mla
                observed=min(arrangement(order,expanded) for order in permutations(range(2*n)))
                require(expected==observed,"bipartite lifting")
                totals["bipartite_orders"]+=factorial(2*n)
            alpha=max(len(S) for k in range(n+1) for S in combinations(range(n),k)
                      if all(not set(e)<=set(S) for e in edges))
            # One special token passes, every original vertex is self-blocked.
            bad3=[frozenset({j}) for j in range(n)]+[frozenset({i,j,n}) for i,j in edges]
            require(exact(n+1,3,bad3)==weight(alpha+1,3),"triple threshold")
            totals["simple_graphs"]+=1
    return dict(totals)


if __name__=="__main__":
    import json
    from pathlib import Path
    text=json.dumps(dict(chain=enumerate_chains(),reductions=reductions()),indent=2)+"\n"
    path=Path(__file__).with_name("rankgraphs.json")
    if path.exists():require(path.read_text(encoding="utf8")==text,"changed")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(text)
    print(text)
