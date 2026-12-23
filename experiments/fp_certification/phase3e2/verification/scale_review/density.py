"""Equal reward per cut. Generate the exact optimal policy using rational arithmetic."""
from fractions import Fraction as F
from itertools import accumulate

from .schedules import require


def sum_prefix(n,f):
    return n*f+F(n*(n+1),2)


def density(n,m,free=0):
    """n positive unit-price runs, m double-price runs. Unit density and free mass."""
    require(type(n) is int and type(m) is int and n>=0 and m>=0 and free>=0,"invalid counts")
    f=F(free)
    if not n or not m:
        return dict(randomized=F(1),deterministic=F(1),policy={"1"*n+"2"*m:F(1)})
    loss,r=max((F(k)/sum_prefix(n+2*k-1,f),k) for k in range(1,m+1))
    L=n+2*m-1
    p=[]
    last=F(0)
    for j in range(1,L+1):
        last=min(loss*(f+j),1-last)
        p.append(last)
    require(sum(p)==m,"incomplete marginals")
    return dict(randomized=1-loss,deterministic=1-1/(f+n+1),tight=r,marginals=p)


def systematic(p):
    """Finite policy over schedules with these exact one-cut-in-progress probabilities."""
    prefix=list(accumulate(p,initial=F(0)))
    m=int(prefix[-1])
    require(m==prefix[-1] and all(0<=x<=1 for x in p) and
            all(u+v<=1 for u,v in zip(p,p[1:])),"invalid marginal vector")
    offsets=sorted({F(0),F(1),*((-x)%1 for x in prefix)})
    weights={}
    for a,b in zip(offsets,offsets[1:]):
        prev=0
        path=""
        for j,x in enumerate(prefix[1:],1):
            if (x+a)//1==prev:continue
            path+="1"*(j-1-len(path)-path.count("2"))+"2"
            prev+=1
        path+="1"*(len(p)+1-len(path)-path.count("2"))
        require(prev==path.count("2")==m and len(path)+m==len(p)+1,"illegal schedule")
        weights[path]=weights.get(path,F(0))+(b-a)
    return weights


def limited_support(n,k,free=0):
    require(type(n) is int and n>0 and 1<=k<=n+1 and free>=0,"invalid support size")
    return 1-1/(sum_prefix(n+1,F(free))-sum_prefix(n+1-k,F(free)))
