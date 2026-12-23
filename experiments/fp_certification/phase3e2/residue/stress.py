"""Pinned small exhaustive tests and independent one-step-relaxation comparison."""
from random import Random
from hashlib import sha256
from collections import Counter
from pathlib import Path
from copy import deepcopy
import sys
import psutil
from ..trial.config import wire,require,write
from ..rounding import transfer as one
from . import suffix,check
from .suffix import AP,fp


def brute(A,B,d,L,R):
    forward=lambda a:[a.lo+j*a.step for j in range((a.hi-a.lo)//a.step+1)]
    good=[(check.calc(x,L)-check.calc(y,R),x,y)
            for x in forward(A) for y in forward(B) if x-y>=d]
    return min(good)[0],len(good)


def old(A,B,d,L,R):
    for a,b in zip(L,R,strict=True):
        U,V=AP(A.lo+a,A.hi+a,A.step),AP(B.lo+b,B.hi+b,B.step)
        d=one.minimum(U,V,d+a-b)[0]
        def hull(G):
            value=one.rounded(G,1)
            return AP(*value,one.stride(value))
        A,B=hull(U),hull(V)
    return d


def test():
    psutil.Process().cpu_affinity([11])
    rng=Random(68913271)
    hits=Counter()
    strict=three=lost=None
    stream=sha256()
    def run(A,B,d,L,R,full=True):
        nonlocal strict,three,lost
        record=suffix.search(A,B,d,L,R)
        require(check.verify(A,B,d,L,R,record),"certificate")
        args=[vars(A),vars(B),d,L,R]
        stream.update(wire([args,record]))
        hits["tests"]+=1
        hits["segments"]+=len(record["blocks"])
        hits["reversed"]+=record["opposite"]
        n=max([len(x) for t,x in record["blocks"]]+[0])
        hits["three"]+=int(n==3)
        if n==3 and three is None:three=[args,record]
        if full:
            z,c=brute(A,B,d,L,R)
            require(z==record["value"],"not minimal")
            hits["pairs"]+=c
            if len(L)==len(R):
                earlier=old(A,B,d,L,R)
                require(z>=earlier,"must dominate memoryless relaxation")
                hits["tighter"]+=int(z>earlier)
                if z>0 and earlier<=0:
                    hits["new_strict"]+=1
                    if strict is None:strict=[args,record,earlier]
        else:hits["broad"]+=1
        fake=deepcopy(record)
        fake["value"]+=1
        try:check.verify(A,B,d,L,R,fake)
        except (AssertionError,ValueError,RuntimeError,ArithmeticError):hits["rejected"]+=1
        else:raise RuntimeError("accepted a false value")
        if record["blocks"]:
            bad=deepcopy(record)
            bad["blocks"].pop()
            try:check.verify(A,B,d,L,R,bad)
            except (AssertionError,ValueError,RuntimeError,ArithmeticError):hits["truncated"]+=1
            else:raise RuntimeError("accepted truncation")
    for i in range(7600):
        g=1<<rng.choice([0,0,0,1,3,30,110,136,149,201,235])
        base=rng.choice([0,-1,1,1,1])*(1<<24)
        def ap(place):
            a=(place+rng.randint(-13,3))*g
            p=g<<rng.randrange(4)
            return AP(a,a+p*rng.randrange(9),p)
        A=ap(base)
        B=ap(base if i%3 else -base)
        t=A.hi-B.lo-g*rng.randrange(50)
        m=rng.randint(1,7)
        def seq(n):return [g*(rng.randint(-23,23)+rng.choice([0,0,0,0,1,-1])*base) for _ in range(n)]
        L=seq(m)
        R=seq(m if i%8 else rng.randint(1,8))
        run(A,B,t,L,R)
    for k in [1,2,5,15]:
        M=(1<<267)
        run(AP(-M,M,1),AP(-M,M,4),-9,[0,1<<130,-3]*k,[61,-19,1<<135]*k,False)
    return dict(counters=dict(hits),three=three,strict=strict,digest=stream.hexdigest())


if __name__=="__main__":
    path=Path(__file__).with_name("stress.json")
    result=test()
    if "--save" in sys.argv:write(path,wire(result))
    else:require(path.read_bytes()==wire(result),"stress drift")
    print(result["counters"])
