"""Independent I5 potential, arbitrary hidden populations and earliest possible clean leaves."""
from itertools import combinations,product,combinations_with_replacement
from functools import lru_cache
from math import prod
from hashlib import sha256
from pathlib import Path
from .audit import game
from .strategy import check
import json,argparse
import psutil


@lru_cache(None)
def moves(length,k):
    def compositions(left,prefix,minimum):
        if prefix and left>=minimum:yield prefix+(left,)
        if len(prefix)>=k-1:return
        for z in range(minimum,left//2+1):yield from compositions(left-z,prefix+(z,),z)
    return tuple(compositions(length,(),1))


@lru_cache(None)
def potential(shape,L,t):
    n=prod(shape)
    best=0
    for axis,size in enumerate(shape):
        def child(extent):
            return tuple(sorted(shape[:axis]+(extent,)+shape[axis+1:]))
        for choices in moves(size,L):
            if (size-max(choices))*(n//size)<t:continue
            rest=min(potential(child(x),L,t)+potential(child(size-x),L,t) for x in choices)
            best=max(best,1+rest)
    return best


def first(shape,r,s,L):
    n=prod(shape)
    lo,hi=0,n
    while lo<hi:
        mid=(lo+hi+1)//2
        if r*potential(shape,L,mid)>=s-r+1:lo=mid
        else:hi=mid-1
    return lo


def run():
    total=0
    cases=0
    inhomogeneous=0
    single=0
    first_shortfall=None
    for a in range(2,10):
        for b in range(a,12):
            for k in range(2,a*b+1):
                actual=first((a,b),1,k-1,2)
                evenly=(a*b)//k
                if actual<evenly and first_shortfall is None:first_shortfall=(a,b,k,evenly,actual)
                check(actual<=evenly,"pigeonhole")
    for shape in ((2,),(3,),(4,),(5,),(6,),(7,),(2,2),(2,3),(3,3),(2,4),(2,2,2),(2,2,3)):
        for r,L in product(range(1,4),range(2,5)):
            full=r*prod(shape)
            for s in range(r,min(full,7)):
                stop=s-r+1
                for b in (stop-1,stop):
                    gain=full-max([0]+[game((shape,)*h,L,b,s) for h in range(1,r+1)])
                    bound=0 if b<stop else first(shape,r,s,L)
                    check(gain==bound,(shape,r,s,L,b,gain,bound))
                    total+=1
                cases+=1
                if game.cache_info().currsize>100000:game.cache_clear()
    for dims in (((2,3),(6,)),((3,4),(2,2,3)),((2,2,2),(2,4)),((1,6),(2,3),(6,))):
        for s,L in product(range(len(dims),6),range(2,5)):
            k=len(dims)
            n=prod(dims[0])
            depth=s-k+1
            gain=k*n-game(tuple(sorted(dims)),L,depth,s)
            expected=max(i for i in range(1,n+1) if sum(potential(z,L,i) for z in dims)>=depth)
            check(gain==expected,"different products")
            inhomogeneous+=1
            if game.cache_info().currsize>75000:game.cache_clear()
    for n,r in product(range(2,23),range(1,8)):
        for s in range(r,r*n):
            check(first((n,),r,s,2)==n//((s+r)//r),"binary formula")
            check(first((n,),r,s,n)==n-((s-r+1+r-1)//r),"full formula")
            single+=2
    return dict(dynamic=total,scenarios=cases,heterogeneous=inhomogeneous,one_axis=single,
                volume_shortfall=first_shortfall,source=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--save",action="store_true")
    opt=a.parse_args()
    psutil.Process().cpu_affinity([19])
    file=Path(__file__).with_suffix(".json")
    data=run()
    encoded=json.dumps(data,sort_keys=True).encode()
    print(data,flush=True)
    if opt.save:
        with file.open("xb") as f:f.write(encoded)
    else:check(file.read_bytes()==encoded,"drift")
