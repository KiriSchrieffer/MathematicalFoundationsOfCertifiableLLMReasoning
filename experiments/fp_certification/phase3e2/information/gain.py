"""Exact dense Boolean games. Compare all guarantees with a fixed largest-leaf policy."""
from math import prod
from functools import lru_cache
from fractions import Fraction
from itertools import combinations_with_replacement
from collections import Counter
from pathlib import Path
from hashlib import sha256
import psutil
import sys
from ..trial.config import wire,write,require
from .audit import game


@lru_cache(None)
def fixed(roots,s,b):
    if b==0 or len(roots)==0:return sum(prod(x) for x in roots)
    i=max(range(len(roots)),key=lambda k:prod(roots[k]))
    n=roots[i]
    if prod(n)==1:return len(roots)
    j=max(range(len(n)),key=lambda k:n[k])
    leaves=roots[:i]+roots[i+1:]
    a=n[:j]+(n[j]//2,)+n[j+1:]
    c=n[:j]+(n[j]-n[j]//2,)+n[j+1:]
    after=[(a,),(c,)]+([(a,c)] if len(roots)<s else [])
    return max(fixed(tuple(sorted(leaves+child)),s,b-1) for child in after)


def check():
    psutil.Process().cpu_affinity([16])
    trials=[]
    worst={}
    digest=sha256()
    totals=Counter()
    for d in range(1,5):
        for shape in combinations_with_replacement(range(2,17),d):
            v=prod(shape)
            for r in range(1,6):
                n=r*v
                if n>16:continue
                key="axis" if d==1 else ("dyadic" if all(not a&(a-1) for a in shape) else "multi")
                for s in range(r,n+1):
                    for b in range(n-r+1):
                        e=b+r-s
                        exact=n-max(game((shape,)*k,2,b,s) for k in range(1,r+1))
                        ours=n-max(fixed((shape,)*k,s,b) for k in range(1,r+1))
                        require(0<=ours<=exact<=n-s,"domain")
                        if e<=0:require(exact==0,"delay")
                        else:
                            require(exact*(s+1)<=e*n,"real upper")
                            for t in range(1,v+1):
                                require(exact<=e*(t-1)+max(n-s*t,0),"integer threshold")
                                totals["thresholds"]+=1
                            if exact:
                                f=Fraction(ours,exact)
                                require(f>=Fraction(1,3 if key=="multi" else 2),"uniform guarantee")
                                if key not in worst or f<worst[key][0]:worst[key]=(f,[shape,r,s,b,ours,exact])
                                totals["positive"]+=1
                        digest.update(wire([shape,r,s,b,exact,ours]))
                        totals["tested"]+=1
    for j in (2,3,4,5,6,10,20,40,80):
        s=1<<j
        n=s*s
        den=n//(s+1)
        require(den==s-1 and (n//s)//2==s//2,"dyadic forced upper")
        trials.append(dict(dimension=n,obstacles=s,optimum=den,bound=s//2))
    return dict(counts=dict(totals),digest=digest.hexdigest(),minimum={k:[str(r),p] for k,(r,p) in worst.items()},
                forced=trials)


if __name__=="__main__":
    path=Path(__file__).with_name("gain.json")
    data=check()
    if "--save" in sys.argv:write(path,wire(data))
    else:require(path.read_bytes()==wire(data),"changed results")
    print(data["counts"],data["minimum"])
