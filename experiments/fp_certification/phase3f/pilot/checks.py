"""Finite independent challenges for the proposed paper structure. No model labels."""
import sys
from itertools import permutations,combinations
from collections import Counter
from random import Random
from hashlib import sha256
from . import geometry as g
from .base import OUT,archive,wire,need
import psutil


def subsets(m,n):
    return [z for z in range(1,1<<m) if z.bit_count()<=n]


def as_edges(m,edges):
    return [tuple(j for j in range(m) if z>>j&1) for z in edges]


def permchar(m,n):
    terms=subsets(m,n)
    for perm in permutations(range(m)):
        last=[max(i for i,t in enumerate(perm) if z>>t&1) for z in terms]
        yield perm,last


def words(m,n):
    values=[]
    weights=[(i+1)**n-i**n for i in range(m)]
    for z in range(1<<m):
        options=[i for i in range(m) if z>>i&1]
        cuts=sum(((z>>i)^(z>>(i+1)))&1 for i in range(m-1))
        values.append((cuts,sum(weights[i] for i in options)))
    return values


def brute(m,n,H):
    T=subsets(m,n)
    active=[i for i,z in enumerate(T) if z in H]
    vals=words(m,n)
    profits=[0]*m
    allowed=set()
    for _,last in permchar(m,n):
        union=set(last[i] for i in active)
        key=sum(1<<t for t in union)
        if key in allowed:continue
        allowed.add(key)
        for z,(cost,value) in enumerate(vals):
            if not z&key:profits[cost]=max(profits[cost],value)
    return [max(profits[:i+1]) for i in range(m)]


def all_sets(m,n,count,ledger):
    T=subsets(m,n)
    for bits in range(1<<len(T)):
        H=[z for i,z in enumerate(T) if bits>>i&1]
        a=as_edges(m,H)
        literal=brute(m,n,H)
        need(g.ordered_curve(m,n,a)==literal,"subset recurrence")
        need(g.bundle_curve(m,n,a)==literal,"bundles")
        count["set_systems"]+=1
        count["all_budgets"]+=m
        ledger.update(wire([m,n,H,literal]))


def sparse(m,n,count,ledger):
    T=subsets(m,n)
    fmt={}
    for s in range(1,1+m):
        def lists(min_i,capacity,depth):
            if depth==0:
                yield ()
                return
            for j in range(min_i,len(T)):
                d=T[j].bit_count()
                if capacity-d>=depth-1:
                    for rest in lists(j,capacity-d,depth-1):yield (T[j],*rest)
        for edges in lists(0,m,s):
            lengths=tuple(sorted(e.bit_count() for e in edges))
            key=tuple(g.accumulate(lengths))
            if key not in fmt:fmt[key]=[g.profile(m,n,lengths),[m**n]*m]
            target,actual=fmt[key]
            masks=as_edges(m,edges)
            for z in combinations(range(1,m+1),s):
                if any(t<d for t,d in zip(z,key)):continue
                perm=g.transfer(m,masks,z)
                need(sorted(perm)==list(range(m)) and
                     all(1+max(perm.index(v) for v in line) in z for line in masks),"unhit obstruction")
                count["orders_constructed"]+=1
            if m<=5:
                curve=brute(m,n,edges)
            else:
                curve=g.ordered_curve(m,n,masks)
            need(all(lo<=hi for lo,hi in zip(target,curve)),"insufficient sparse guarantee")
            for i,y in enumerate(curve):actual[i]=min(y,actual[i])
            count["sparse_systems"]+=1
    for key,(a,b) in fmt.items():
        need(a==b,"matching not extremal")
        ledger.update(wire([m,n,key,a]))
        count["profiles"]+=1


def blocker_test(m,n,count):
    """Universal iff sign certificate, including the different one-cut condition."""
    T=subsets(m,n)
    bits={z:1<<i for i,z in enumerate(T)}
    values=words(m,n)
    allpol=set()
    for order,last in permchar(m,n):
        for word,(cuts,score) in enumerate(values):
            cover=sum(1<<i for i,r in enumerate(last) if word>>r&1)
            allpol.add((cover,cuts))
    for N in range(1<<len(T)):
        negatives=[z for z in T if N&bits[z]]
        for budget in range(m):
            accepted={a for a,b in allpol if b<=budget and not N&a}
            combined=0
            for a in accepted:combined|=a
            for proposal in accepted:
                ideal=combined==proposal
                A=[i for i in range(m) if proposal&bits[1<<i]]
                B=sorted(set(range(m))-set(A))
                required=sum(bits[1<<i] for i in B)
                if budget==0:
                    yes=bool(N) or len(A)==m
                elif budget==1 and n>=2 and A and B:
                    prefix=all(not (proposal&bits[(1<<a)|(1<<b)]) for a in A for b in B)
                    yes=(required&N)==required and (not prefix or all(any(u>>a&1 for u in negatives) for a in A))
                else:
                    if n>=2:
                        for a in A:
                            for b in B:
                                target=bits[(1<<a)|(1<<b)]
                                if not proposal&target:required|=target
                    yes=required&N==required
                need(ideal==yes,"wrong necessity or sufficiency")
                if budget>=2 and yes:
                    # Deleting any mandatory type can be detected by one legal policy.
                    for i in range(len(T)):
                        if required>>i&1:
                            alt=N^(1<<i)
                            need(any(c<=budget and not (e&alt) and e&~proposal
                                 for e,c in allpol),"nonminimal blocker")
                            count["necessary"]+=1
                count["dominance_tests"]+=1


def run():
    pool=psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([pool[-1]])
    c=Counter()
    sha=sha256()
    for m in range(1,4):
        for n in (1,2,3,4):
            all_sets(m,n,c,sha)
            blocker_test(m,n,c)
    all_sets(4,2,c,sha)
    for m,n in [(2,2),(3,2),(4,2),(4,3),(5,2),(5,3),(6,2)]:
        sparse(m,n,c,sha)
    rng=Random(41223)
    for t in range(300):
        m=rng.randint(3,7)
        n=rng.randint(2,6)
        T=subsets(m,n)
        H=rng.sample(T,rng.randint(0,min(8,len(T))))
        a=as_edges(m,H)
        ref=g.ordered_curve(m,n,a)
        need(g.bundle_curve(m,n,a)==ref,"random bundle")
        c["random"]+=1
    for m in range(2,34):
        for s in range(1,m//2+1):
            exact=g.profile(m,2,[2]*s)
            for b in range(2*s+1):
                a=g.rank_two_loss(m,s,b)
                r=g.rectangle_loss(m,s,b)
                need(m*m-exact[min(m-1,b)]==a,"quadratic profile")
                if b>=2:need(a>r,"post-two crossover")
                if b==1:need((a<r)==(m>4*s) and (a==r)==(m==4*s),"first crossover")
                if m>=3*s and b>0 and b%2==0:need(a-r==2*s*s,"constant separation")
                c["quadratic_budget_tests"]+=1
            if m<=11:
                bad=[(j,j+s) for j in range(s)]
                ords=g.ordered_curve(m,2,bad)
                need(ords==exact,"ordered subset offer")
                rect=g.rectangles_exact(m,s,2*s)
                need(all(v==m*m-g.rectangle_loss(m,s,b) for b,v in enumerate(rect)),"rectangles")
                c["root_intersections"]+=1
    example={}
    for m,s in [(4,2),(8,2),(9,2),(13,3),(17,4)]:
        example[f"{m},{s}"]=dict(
            rank=[m*m-g.rank_two_loss(m,s,b) for b in range(2*s+1)],
            rect=[m*m-g.rectangle_loss(m,s,b) for b in range(2*s+1)])
    return dict(counts=dict(c),ledger=sha.hexdigest(),examples=example)


if __name__=="__main__":
    report=run()
    archive(OUT/"combinatorics.json",wire(report),"--save" in sys.argv)
    print(report)
