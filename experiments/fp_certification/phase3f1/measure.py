"""Distinguish a uniform value curve from the whole attainable language.

The test for unrestricted measures uses explicit supports, not decision-list
frontiers. Frontier equality is separately sufficient for symmetric support mass.
"""
from .base import OUT,records,need,receipt
from .language import Language,atoms
from .information import root,sub
from itertools import permutations,product
from collections import Counter,defaultdict
from functools import lru_cache
import sys,json


def implied(t,G):
    covered=0
    for h in G:
        if h&t==h:covered|=h
    return covered==t


def basis(J,H,K):
    neg={t for t in H-K if not implied(t,H-{t})}
    pos={t for t in J-H if not implied(t,H)}
    return neg,pos


def exact_all(lo,hi):
    return all(implied(t,hi) for t in lo-hi)


def explicit(m,n,H,mass):
    """Calculate directly over all orders. mass maps concrete support to its weight."""
    score=[0]*m
    for order in permutations(range(m)):
        def ends(t):
            return max(i for i,j in enumerate(order) if (1<<j)&t)
        blocked={ends(t) for t in H}
        slots=[0]*m
        for t,v in mass.items():slots[ends(t)]+=v
        for word in product((0,1),repeat=m):
            if any(word[i] for i in blocked):continue
            z=sum(v*t for v,t in zip(word,slots,strict=True))
            c=sum(x!=y for x,y in zip(word,word[1:]))
            for b in range(c,m):score[b]=max(score[b],z)
    return score


def examples():
    m,n=5,3
    K={1,2,4,25,26}
    J=K|{12}
    uniform=Counter(sum(1<<a for a in set(w)) for w in product(range(m),repeat=n))
    adjusted={h:[0,4,4,1][h.bit_count()] for h in uniform}
    v0=[explicit(m,n,T,uniform) for T in (K,J)]
    v1=[explicit(m,n,T,adjusted) for T in (K,J)]
    need(v0[0]==v0[1]==[0,8,37,37,37] and v1[0][-1]==21 and v1[1][-1]==19,"symmetric counterexample")
    a,b={3},{3,1}
    nonuniform=[explicit(2,2,T,{1:7,2:1,3:2}) for T in (a,b)]
    need(Language(2,a).frontier()==Language(2,b).frontier() and nonuniform==[[0,7],[0,1]],"asymmetric")
    # Valid Max-of-4 root: m=q=2, two low tokens in any of three position pairs.
    types,policies,N=root(2,2,3)
    t=2
    free=137
    def curve(world):
        return tuple(max(s.bit_count() for s,b in policies.items() if b<=p and not s&world) for p in (0,1))
    def determined(mask):
        return len({curve(t|w) for w in sub(mask)})==1
    prices=[(x.bit_count(),x) for x in sub(free) if determined(free^x)]
    need(min(prices)==(1,1) and (2,136) in prices and not determined(free^128)
         and not determined(free^8),"pruning counterexample")
    return dict(symmetric=dict(inner=sorted(J),outer=sorted(K),uniform=v0,
                              adjusted=v1,total=sum(adjusted.values())),
                named_mass=nonuniform,greedy=dict(root=[2,2,2],K=4,unknown=free,
                    known_bad=t,greedy_keep=136,minimum_keep=1,values=curve(t)))


def all_small(m,n,D):
    types,policies,N=root(m,n,D)
    allpoints=(1<<N)-1
    # The full set of legal, named accepted sets. A subcube is resolved
    # if the lists are literally identical for all its point completions.
    legal=[]
    seen={}
    for world in range(allpoints+1):
        family=frozenset(a for a in policies if not world&a)
        union=0
        for a in family:union|=a
        need(seen.setdefault(union,family)==family,"same union with different full language")
        legal.append(family)
    @lru_cache(None)
    def determined(x,u):
        return len({legal[x|v] for v in sub(u)})==1
    support=[{z for z,p in types.items() if p&t} for t in range(allpoints+1)]
    checks=0
    for y in range(allpoints+1):
        costs=[0]*(allpoints+1)
        for f in range(allpoints+1):
            K,H,J=support[y&~f],support[y],support[y|f]
            known=determined(y&~f,f)
            need(known==exact_all(J,K),"named sufficiency")
            if not known:costs[f]=1+min(costs[f^i] for i in atoms(f))
            neg,pos=basis(J,H,K)
            price=len(neg)+sum((types[h]&f).bit_count() for h in pos)
            need(costs[f]==price,"named minimum")
            checks+=1
    return checks


def run(save):
    checks=sum(all_small(*args) for args in [(1,1,1),(2,1,1),(2,2,1),(3,1,2),(2,3,1),(2,2,2),(3,2,1)])
    r=json.loads((OUT/"residuals.json").read_bytes())
    kept={tuple(x["key"]):x["kept"] for x in records("refinement/point_minimum.gz")}
    result=Counter(world_checks=checks)
    rosters=defaultdict(Counter)
    additional=[]
    for row in r["roots"]:
        seed,q,m,n=key=tuple(row["key"])
        J,H,K=map(set,(row["inner"],row["true_edges"],row["outer"]))
        pos=defaultdict(list)
        for t,x,j,sg,y in row["open"]:pos[t].append([x,j,sg,y])
        revealed={t for t,_ in kept[key]}
        weak=J-(revealed-H)
        strong=K|(revealed&H)
        need(Language(m,weak).frontier()==Language(m,strong).frontier(),"uniform proof failed under symmetry")
        neg,yes=basis(J,H,K)
        need(revealed<=neg|yes,"redundant uniform sign")
        card=len(neg)+sum(len(pos[t]) for t in yes)
        need(exact_all(J-yes,K|neg),"coverage closure")
        # Verify cardinality and indispensability of all nonuniform records.
        for t in neg:
            need(any(x[2]<=0 for x in pos[t]) and not exact_all(J-yes,K|(neg-{t})),"missing negative")
        for t in yes:
            need(all(x[2]>0 for x in pos[t]) and not exact_all(J-(yes-{t}),K|neg),"missing positive")
        extra=(neg|yes)-revealed
        need(bool(extra)!=exact_all(weak,strong),"failure flags")
        if extra:
            points=[]
            for t in sorted(extra):
                terms=pos[t]
                if t in neg:terms=[next(x for x in terms if x[2]<=0)]
                points.append([t,terms])
            additional.append(dict(key=list(key),types=points))
        summary=rosters["4-64" if seed<62000 else "5-64"]
        summary["equivalent_rank_languages"]+=1
        summary["uniform_record_count"]+=sum(len(ts) for z,ts in kept[key])
        summary["more_needed_roots"]+=int(bool(extra))
        summary["any_measure_adverse"]+=len(neg)
        summary["any_measure_positive_types"]+=len(yes)
        summary["any_measure_positive_records"]+=sum(len(pos[t]) for t in yes)
        summary["any_measure_minimum"]+=card
    result.update(sum(rosters.values(),Counter()))
    result["affected_models"]=len({e["key"][0] for e in additional})
    need(result["uniform_record_count"]==188 and result["any_measure_minimum"]==198,"record costs")
    data=dict(summary=dict(result),by_shape=dict(rosters),additional=additional,examples=examples())
    receipt("measure.json",data,save)
    print(result,data["examples"])


if __name__=="__main__":run("--save" in sys.argv)
