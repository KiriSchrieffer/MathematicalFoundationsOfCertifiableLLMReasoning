"""Independent tests of the single-failed-rival restriction of signal bisection."""
from collections import Counter
from itertools import product
from random import Random
from .adversarial import table,scalar,require,H,inspect,L,T
from .. import solver
from ....phase3d2 import cells


def transitions():
    # Each elementary edge status has one of three possible outcomes.
    kinds=((-1,-1),(-1,0),(2,2))
    stats=Counter()
    for entries in product(kinds,repeat=8):
        spec=[[entries[2*j:2*j+2] for j in range(4)]]
        start,f,s=table([spec])
        box=start[0]
        g=cells.bounds(start,f)[0]
        h=cells.bounds(start,s)[0]
        if min(g)>=T or min(h)>=L:
            continue
        old=list(cells.bisect(box,g,f,"signal"))
        old_positive=any(int(a.min())>=T for a in cells.bounds(old,f))
        both_blocked=all(int(x.min())<L for x in cells.bounds(old,s))
        has_good=any(all(x>=2 for x,y in vals) for vals in spec[0])
        failed=sum(int(t<T) for t in g)
        updated=solver.guard(box,g,h,f,s,old)
        require((updated is not None)==bool(both_blocked and has_good),"signal criterion")
        if old_positive or failed==1:
            require(updated is None,"should retain the prior cut")
        stats["tested"]+=1
        stats["protected"]+=int(old_positive)
        stats["one_failed"]+=int(failed==1)
        stats["two_failed_strict"]+=int(updated is not None)
    return dict(stats)


def forests(count=100):
    rng=Random(22147)
    stats=Counter()
    details=Counter()
    for k in range(count):
        specs=[]
        for _ in range(2):
            rows=[]
            for i in range(3):
                col=[]
                for j in range(rng.randint(1,4)):
                    hi=rng.randrange(-3,6)
                    col.append([(hi-rng.randrange(3),hi)])
                rows.append(col)
            specs.append(rows)
        roots,f,s=table(specs,rng)
        results=inspect(roots,f,s,H(1+k%5),"signal",4,stats)
        base=results["vanilla"]
        require(results["terminal"][0]==base[0],"G1 cannot improve a single failure direction")
        for old,new in zip(base[0],results["prune"][0]):
            require(old.keys()==new.keys(),"single direction coverage not invariant")
            for x in old:
                require(old[x][1:]==new[x][1:],"unexpected first-depth change")
                details["same_depth_and_first_size"]+=1
                details["earlier_in_BFS"]+=int(old[x][0]>new[x][0])
        details["saved_cuts"]+=len(base[3])-len(results["prune"][3])
    return dict(invariants=dict(details),run_counts=dict(stats))


def hand_case():
    vectors=[(-4,2),(2,-1),(2,2),(2,2)]
    spec=[[[ (a,a),(b,b)] for a,b in vectors]]
    roots,f,s=table([spec])
    stats=Counter()
    result=inspect(roots,f,s,H(1),"signal",1,stats)
    sizes=[len(result[t][0][0]) for t in ("vanilla","terminal","prune")]
    require(sizes==[0,2,2],"two competing defects")
    return dict(coverage=sizes,rows=vectors,counts=dict(stats))


def dominant_rival(n=55):
    rng=Random(602)
    stats=Counter()
    multi=0
    for rep in range(n):
        spec=[]
        for pos in range(3):
            axis=[]
            for t in range(rng.randint(2,4)):
                z=rng.randint(-4,4)
                f=(z+rng.randrange(2)+int(pos==0),z,z+rng.randrange(2))
                axis.append([(v,v+rng.randrange(2)) for v in f])
            spec.append(axis)
        # Rival 1 wins every local minimizer tie against rival 2,
        # and rival 0 is uniformly higher than rival 1.
        roots,f,s=table([spec],rng)
        g=cells.bounds(roots,f)[0]
        h=cells.bounds(roots,s)[0]
        multi+=int(sum(int(x<T) for x in g)>=2 and h.min()<L)
        versions=inspect(roots,f,s,H(1+rep%6),"signal",4,stats)
        old=versions["vanilla"][0]
        require(versions["terminal"][0]==old,"dominated column should not be needed")
        for masked,pruned in zip(old,versions["prune"][0]):
            require(masked.keys()==pruned.keys() and
                    all(masked[x][1:]==pruned[x][1:] for x in masked),"same-depth dominance")
    require(multi>0,"missing multi-rival examples")
    weak=[(-4,-4),(2,-1),(2,2)]
    roots,f,s=table([[[[(a,a),(b,b)] for a,b in weak]]])
    result=inspect(roots,f,s,H(1),"signal",1,Counter())
    sizes=[len(result[t][0][0]) for t in ("vanilla","terminal","prune")]
    require(sizes==[0,1,1],"required smallest-index tie condition")
    return dict(at_least_two_failed=multi,runs=dict(stats),weak_counterexample=weak,cost=sizes)
