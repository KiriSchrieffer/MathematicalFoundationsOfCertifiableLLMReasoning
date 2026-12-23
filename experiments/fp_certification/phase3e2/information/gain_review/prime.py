"""Volume-only rule for binary cuts on arbitrary positive integer axes."""
from functools import lru_cache
from fractions import Fraction as Q
from collections import Counter
from math import isqrt
from pathlib import Path
import json


def check(cond,text):
    if not cond:
        raise ArithmeticError(text)


def factor(n):
    if n%3==0:
        return 3,1
    if n%5==0:
        return 5,2
    if n%11==0:
        return 11,4
    u=n//(n&-n)
    if u==1:
        return 2,1
    p=next((d for d in range(7,isqrt(u)+1,2) if u%d==0),u)
    return p,slot(p)


def ratio(n):
    if n%3==0:
        return Q(1,3)
    if n%11==0:
        return Q(4,11)
    return Q(2,5)


@lru_cache(maxsize=8000)
def slot(p):
    return next(k for k in range((2*p+4)//5,p//2+1) if
                57*k*ratio(k)>=8*p and 19*(p-k)*ratio(p-k)>=4*p)


@lru_cache(maxsize=80000)
def move(n,special=False):
    if n<=1:
        return 0,0,False
    if special:
        check(n%3==0 and (n//(n&-n))>3,("flag",n))
        p,k=factor(n//3)
    elif n>3 and n//(n&-n)==3:
        p,k=2,1
    else:
        p,k=factor(n)
    left=n//p*k
    right=n-left
    check(n%p==0 and n<=3*left and 2*left<=n and left>0,("action",n,p,k))
    return left,right,not special and p==5 and (n//5)&((n//5)-1)!=0


def test_capacity(maxv,stats):
    # All payments scaled by twenty-four. For an optional cut, allow stopping at equality.
    # Queried normal subtrees must pay >= volume. Flagged nodes are covered by parents.
    for w in range(2,maxv//2+1):
        @lru_cache(None)
        def optional(v,f):
            p=move(v,f)[0]
            if p<w:
                return 57*w
            c=forced(v,f)
            return min(57*w,c) if p==w else c
        @lru_cache(None)
        def forced(v,f):
            x,y,flag=move(v,f)
            val=min(112*x-40*w,optional(x,False)+optional(y,flag))
            stats["flagged" if f else "normal"]+=1
            if f:
                stats["needs_parent"]+=int(val<24*v)
            else:
                check(val>=24*v,("charge",v,w,x,y,val))
                stats["equal"]+=int(val==24*v)
            return val
        for v in range(2*w,maxv+1):
            if move(v)[0]>=w:
                forced(v,False)
        optional.cache_clear()
        forced.cache_clear()


def test_lengths(stats):
    choices={}
    for p in range(7,300):
        if p==11 or any(p%d==0 for d in range(2,isqrt(p)+1)):
            continue
        k=slot(p)
        if p<=53:
            choices[p]=k
        check(2*p<=5*k and 19*k<=9*p,("ratio",p,k))
    stats["finite_prime_cases"]=choices


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    stats=Counter()
    test_lengths(stats)
    test_capacity(2000,stats)
    payload=json.dumps(dict(stats),indent=2)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
