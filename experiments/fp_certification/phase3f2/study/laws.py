"""E1 against the shipping logic. Literal incidence and ordered input tuples only."""
from ..rankcheck.logic import Language,losses
from ..rankcheck.io import need
from .batch import put,HERE
from itertools import permutations,product
from collections import Counter
from math import isqrt
import sys


def subs(mask):
    s=mask
    while True:
        yield s
        if not s:break
        s=(s-1)&mask


def examine(m,n,tally):
    # One input is sufficient to exclude its type. Count all tuples,
    # including repeated symbols and all within-support permutations.
    population=Counter(sum(1<<a for a in set(x)) for x in product(range(m),repeat=n))
    alphabet=sorted(population)
    size=1<<len(alphabet)
    bymask=[[0]*m for _ in range(size)]
    completions=[0]*size
    for order in permutations(range(m)):
        basis=[0]*m
        for i,h in enumerate(alphabet):
            last=max(order.index(a) for a in range(m) if h>>a&1)
            basis[last]|=1<<i
        for z in product((0,1),repeat=m):
            bill=sum(p!=q for p,q in zip(z,z[1:]))
            use=sum(basis[i] for i,b in enumerate(z) if b)
            val=sum(population[a] for i,a in enumerate(alphabet) if use>>i&1)
            for mask in subs((size-1)^use):
                completions[mask]|=use
                for b in range(bill,m):bymask[mask][b]=max(bymask[mask][b],val)
    profile={}
    for mask in range(size):
        H={z for i,z in enumerate(alphabet) if mask>>i&1}
        solver=Language(m,H)
        values=solver.values(n)
        need(tuple(bymask[mask])==values,"wrong named-label solver")
        union=0
        for i,h in enumerate(alphabet):
            covered=0
            for g in H:
                if not g&~h:covered|=g
            if covered!=h:union|=1<<i
        need(union==completions[mask],"wrong union closure")
        lens=sorted(t.bit_count() for t in H)
        if sum(lens)<=m:
            if tuple(lens) not in profile:
                offset=0
                subset=0
                for length in lens:
                    subset|=1<<alphabet.index(((1<<length)-1)<<offset)
                    offset+=length
                profile[tuple(lens)]=bymask[subset]
            reference=profile[tuple(lens)]
            tau=min(t.bit_count() for t in range(1<<m) if all(t&z for z in H))
            for b in range(1,m):
                need(values[b]-reference[b]>=(len(H)-tau)**n,"T2+")
                tally["T2_positive_budgets"]+=1
        tally["dense_or_sparse_systems"]+=1
        tally["literal_values"]+=m
    if m==1 or len(alphabet)>10:return
    sharp=[0]*(m+1)
    for H in range(size):
        for J in subs((size-1)^H):
            t=min(m,J.bit_count())
            before=bymask[H]
            after=bymask[H|J]
            sharp[t]=max(sharp[t],before[1]-after[1])
            for b in range(m):
                need(before[b]-after[min(m-1,b+1)]<=m**n-(m-t)**n,"A1 displacement")
                tally["A1_shift"]+=1
    for t in range(m+1):
        expected=max(m**n-(m-g)**n-max(max(g-t,0)**n,m**n-(m-g+min(g,n*t))**n) for g in range(m+1))
        need(max(sharp[:t+1])==expected,"A1 sharpness")
        tally["A1_moduli"]+=1


def run(save):
    stats=Counter()
    for m in range(1,5):
        for n in range(1,4):examine(m,n,stats)
    for m in range(2,64):
        for s in range(1,m//2+1):
            profile=losses(m,2,tuple(2*j for j in range(1,s+1)))
            exact=4*s-isqrt(3*s*s+1)
            need((profile[1]<m*s)==(m>4*s) and (profile[1]==m*s)==(m==4*s),"first cut")
            const=True
            for k in range(1,s+2):
                # Integer allocation by unit-at-a-time marginal prices.
                boxes=[0]*k
                for _ in range(s):boxes[boxes.index(min(boxes))]+=1
                axis=sum(x*x for x in boxes)
                const &= profile[min(2*k,m-1)]-axis==2*s*s
                stats["even_checks"]+=1
            need(const==(m>=exact),"integer boundary")
            stats["boundary_parameters"]+=1
    put(HERE/"laws.json",dict(stats),save)
    print(stats)


if __name__=="__main__":run("--save" in sys.argv)
