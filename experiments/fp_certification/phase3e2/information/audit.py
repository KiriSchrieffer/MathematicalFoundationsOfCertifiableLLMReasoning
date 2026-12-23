"""Independent worst-answer game and literal unknown-point trials for I1--I4."""
from collections import Counter
from functools import lru_cache
from itertools import product,combinations,combinations_with_replacement
from fractions import Fraction
from math import prod
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import argparse
import json
import psutil
from . import strategy as s

HERE=Path(__file__).resolve().parent


@lru_cache(None)
def parts(length,L):
    # All labeled compositions, quotient only by permutations of equal sizes.
    options=set()
    for h in range(2,min(L,length)+1):
        for separators in combinations(range(1,length),h-1):
            ends=(0,*separators,length)
            options.add(tuple(sorted(b-a for a,b in zip(ends,ends[1:]))))
    return tuple(sorted(options))


@lru_cache(None)
def game(dirty,L,rem,cap):
    # The class returned as occupied must stay dirty. Its sibling may also
    # be dirty exactly when this would not violate the global upper bound.
    # Hidden placements are fixed ex post, consistent with all responses.
    best=sum(prod(x) for x in dirty)
    if not rem or best==len(dirty):return best
    for index,shape in enumerate(dirty):
        if index and dirty[index-1]==shape:continue
        other=dirty[:index]+dirty[index+1:]
        for i,size in enumerate(shape):
            if i and shape[i-1]==size:continue
            def reduced(t):return tuple(sorted((*shape[:i],t,*shape[i+1:])))
            for div in parts(size,L):
                cost=0
                for extent in set(div):
                    for add in ([False,True] if len(dirty)<cap else [False]):
                        child=(*other,reduced(extent))
                        if add:child=(*child,reduced(size-extent))
                        cost=max(cost,game(tuple(sorted(child)),L,rem-1,cap))
                best=min(best,cost)
    return best


def dense_game():
    hits=0
    strict=0
    dims=((1,),(2,),(3,),(5,),(7,),(2,2),(2,3),(3,3),(3,5),(4,5),(2,2,3),(2,3,3))
    for d,L in product(dims,range(2,6)):
        values=[z[0] for z in s.optimal(d,L)]
        for cap in range(1,4):
            for b in range(cap*(len(values)-1)+2):
                target=s.value(values,cap,b)
                results=[game((d,)*h,L,b,cap) for h in range(1,cap+1)]
                s.check(target==results[-1]==max(results),("multi game",d,L,cap,b,results,target))
                hits+=1
                strict+=int(len(results)>1 and results[-1]>max(results[:-1]))
    return dict(configurations=hits,game_states=game.cache_info().currsize,strict_split=strict)


def trial_points():
    hits=Counter()
    for d in ((2,),(3,),(2,2),(2,3),(3,5),(2,2,2),(1,2,3)):
        universe=list(product(*map(range,d)))
        for cap in range(1,4):
            # At most cap obstructions in cap identical roots.
            for E in combinations(list(product(range(cap),universe)),cap):
                entries=[[] for _ in range(cap)]
                for a,x in E:entries[a].append(x)
                def oracle(a,box):
                    return not any(all(t in vals for t,vals in zip(x,box)) for x in entries[a])
                def pick(a,box,i,choices):
                    for which in range(len(choices)-1,-1,-1):
                        if not oracle(a,s.split(box,i,choices[which])):return which
                    raise ValueError("false witness request")
                for L in (2,3,6):
                    hits["placements"]+=1
                    targets=[r[0] for r in s.optimal(d,L)]
                    path=s.anytime(d,L)
                    bounds=s.volume_curve(d,L,path)
                    online=s.Online(d,cap,L,oracle,pick)
                    issued=list(online.trace())
                    s.check(issued[-1]==cap and online.queries==cap+2*online.paid,"coverage")
                    for b in range(len(targets)*cap):
                        loss=issued[min(b,len(issued)-1)]
                        s.check(loss<=s.value(bounds,cap,b),("online",d,L,cap,E,b))
                        measured=s.known(d,cap,L,cap,b,oracle,pick)
                        s.check(cap<=measured["left"]<=s.value(targets,cap,b),("known",d,L,cap,E,b))
                        hits["paid_horizons"]+=1
                        hits["realized_moves"]+=measured["cuts"]
    return dict(hits)


def critical():
    audit=Counter()
    worst=[]
    for L in range(2,13):
        target=1-Fraction(1,L*(L*L+1))
        sharp=(L*L-L+1,L*L+1)
        optimum,path=s.bottleneck(sharp,L)
        s.check(optimum==target,(L,"sharp witness",optimum,target))
        smallest=Fraction(1)
        arg=None
        dims=[(x,y) for x in range(2,2*L*L+9) for y in range(x,2*L*L+9)]
        dims.extend(combinations_with_replacement(range(2,16),3))
        dims.extend(combinations_with_replacement(range(2,10),4))
        for d in dims:
            opt=[a for a,_ in s.optimal(d,L)]
            s.check(all(opt[i]-opt[i+1]>=opt[i+1]-opt[i+2] for i in range(len(opt)-2)),"convexity")
            any_plan=s.anytime(d,L)
            values=s.volume_curve(d,L,any_plan)
            ratio=s.floor_ratio(values,opt)
            s.check(ratio>=target,(d,L,ratio,target))
            if ratio<smallest:smallest=ratio;arg=d
            audit["shapes"]+=1
            audit["stops"]+=len(values)-1
            if len(d)>2 or d[-1]<=16:
                best,which=s.bottleneck(d,L)
                s.check(s.floor_ratio(s.volume_curve(d,L,which),opt)==best>=ratio,"path")
                audit["bottleneck"]+=1
        s.check(smallest==target,"sharp")
        worst.append(dict(L=L,minimum=str(smallest),shape=arg,witness=sharp,policy=path))
    return dict(**dict(audit),worst=worst)


def private():
    # Compare all compositions to the package's unordered integer partitions.
    @lru_cache(None)
    def direct(d,L,b):
        val=prod(d)**2
        if not b:return val
        for i,n in enumerate(d):
            for partition in parts(n,L):
                val=min(val,sum(direct(d[:i]+(x,)+d[i+1:],L,b-1) for x in partition))
        return val
    total=improved=0
    for L in range(2,7):
        for d in combinations_with_replacement(range(1,11),2):
            best=s.optimal(d,L)
            for b,(f,_) in enumerate(best):
                h=s.square_sum(d,L,b)[0]
                s.check(direct(d,L,b)==h<=f*prod(d),"randomized")
                improved+=int(h<f*prod(d))
                total+=1
    example=s.square_sum((8,2),4,2)
    return dict(states=total,improved=improved,example=str(Fraction(example[0],16)),split=example[1])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    opts=parser.parse_args()
    psutil.Process().cpu_affinity([16])
    start=perf_counter()
    out={}
    for case in (dense_game,critical,private,trial_points):
        out[case.__name__]=case()
        print(case.__name__,str(out[case.__name__])[:360],perf_counter()-start,flush=True)
    out["logic"]={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/"strategy.py")}
    if opts.save:
        with (HERE/"checks.json").open("xb") as f:f.write(json.dumps(out,sort_keys=True).encode())
    else:s.check(json.loads((HERE/"checks.json").read_bytes())==json.loads(json.dumps(out)),"result mismatch")
