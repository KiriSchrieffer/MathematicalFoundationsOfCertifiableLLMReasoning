"""Sharp change-of-support laws. Counts per root, without positional multiplicity."""
from itertools import combinations
from collections import Counter
from hashlib import sha256
from .base import OUT,archive,wire,need
from .checks import words,subsets,permchar
from .geometry import ordered_curve
import sys


def loss1(m,n,t):
    """Choose the size g of the original entirely safe suffix."""
    return max((m**n-(m-g)**n-max(max(g-t,0)**n,m**n-(m-g+min(n*t,g))**n),g)
              for g in range(m+1))


def shifted(m,n,t):
    return m**n-max(0,m-t)**n


def capacities(m,n):
    """Direct complete masks: no structural deadline or promotion theorem."""
    L=subsets(m,n)
    total=1<<len(L)
    layers=[[0]*m for _ in range(total)]
    candidates=set()
    for permutation,last in permchar(m,n):
        for pattern,(changes,value) in enumerate(words(m,n)):
            support=sum(1<<i for i,r in enumerate(last) if pattern>>r&1)
            candidates.add((support,changes,value))
    for bits,b,val in candidates:
        allowed=(total-1)^bits
        x=allowed
        while True:
            layers[x][b]=max(layers[x][b],val)
            if not x:break
            x=(x-1)&allowed
    for i in range(total):
        for b in range(1,m):layers[i][b]=max(layers[i][b],layers[i][b-1])
    return L,layers


def compare(m,n,stats,stamp):
    kinds,values=capacities(m,n)
    nd=len(kinds)
    stats["supports"]+=len(values)
    max_shift=[0]*(m+1)
    max_one=[0]*(m+1)
    for t in range(1,m+1):
        for indices in combinations(range(nd),t):
            added=sum(1<<b for b in indices)
            # Minimum size of a hitting set for the new obligations.
            hit=min(r.bit_count() for r in range(1,1<<m) if all(kinds[b]&r for b in indices))
            limit=shifted(m,n,hit)
            others=((1<<nd)-1)^added
            f=others
            while True:
                hi=values[f]
                lo=values[f|added]
                one=hi[1]-lo[1]
                max_one[t]=max(max_one[t],one)
                for b in range(m):
                    change=hi[b]-lo[min(b+1,m-1)]
                    need(change<=limit,"hitting-set bound")
                    if b>0:max_shift[t]=max(max_shift[t],change)
                    stats["budget_comparisons"]+=1
                stats["nested_pairs"]+=1
                if not f:break
                f=(f-1)&others
        need(max_one[t]==loss1(m,n,t)[0],"not sharp at one cut")
        need(max_shift[t]==shifted(m,n,t),"not sharp after one extra cut")
    stamp.update(wire([m,n,max_one,max_shift]))


def run():
    stats=Counter()
    stamp=sha256()
    for m,n in ((2,1),(2,2),(3,2),(3,3),(3,4),(4,2),(4,3),(5,2)):
        compare(m,n,stats,stamp)
    for m in range(2,10):
        for t in range(1,m+1):
            for n in range(1,6):
                best,g=loss1(m,n,t)
                # T contains precisely the words meeting the suffix of g symbols.
                # The first m-g symbols therefore fail already on their pure words.
                failed=[(a,) for a in range(m-g)]
                members=list(range(m-g,m-g+min(n*t,g)))
                groups=[tuple(members[k::min(t,g)]) for k in range(min(t,g))]
                need(all(1<=len(x)<=n for x in groups),"split")
                C=ordered_curve(m,n,failed)
                D=ordered_curve(m,n,failed+groups)
                need(C[1]-D[1]==best,"extremal witness")
                stats["one_cut_families"]+=1
    return dict(stats=dict(stats),digest=stamp.hexdigest(),example=dict(m=9,n=2,t=1,
      original=ordered_curve(9,2,[(i,) for i in range(7)]),
      narrowed=ordered_curve(9,2,[(i,) for i in range(7)]+[(7,8)]),sharp=loss1(9,2,1)[0],
      extra_cut_bound=shifted(9,2,1)))


if __name__=="__main__":
    data=run()
    archive(OUT/"stability.json",wire(data),"--save" in sys.argv)
    print(data)
