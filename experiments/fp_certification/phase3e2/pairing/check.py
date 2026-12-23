"""Independent bounded shape policy, access accounting, and all-stop guarantee checks."""
from collections import defaultdict,deque
from struct import iter_unpack
from math import prod
from hashlib import sha256
from functools import lru_cache
from ..information.referee import policy as checker
from ..information import replay
from ..pipeline import require
import numpy as np
import gzip


@lru_cache(None)
def cut(a,b,name):
    if name=="Largest":return (a*b,0,0,a//2) if a>=b else (a*b,0,1,b//2)
    require(name=="Paired" and 1<=a<=8 and 1<=b<=8 and a*b>1,"outside audited shapes")
    left=(0,0,1,1,2,2,2,3,4)
    # The only special sides encountered on these shapes are 3,6 with equal fraction 1/3.
    if a in (3,6):return left[a]*b,1,0,left[a]
    if b in (3,6):return left[b]*a,1,1,left[b]
    if left[a]*b>=left[b]*a:return left[a]*b,0,0,left[a]
    return left[b]*a,0,1,left[b]


def ordered(shape,table,name,rec,log):
    active=defaultdict(deque)
    def add(root,x,y):
        size=x.bit_count()*y.bit_count()
        if size<=1:return
        u,p,axis,count=cut(x.bit_count(),y.bit_count(),name)
        active[u,p].append((root,x,y,axis,count))
    a,b=shape
    oracle=checker._Oracle(table)
    for root in range(len(table)):
        x,y=(1<<a)-1,(1<<b)-1
        require(not oracle.test(root,x,y),"initial status")
        add(root,x,y)
    for idx,X,Y,Z,W in iter_unpack("<IBBBB",log):
        require(bool(active),"redundant action")
        first=max(active)
        root,x,y,axis,count=active[first].popleft()
        if not active[first]:del active[first]
        require(root==idx,"incorrect priority")
        mask=y if axis else x
        small=0
        for _ in range(count):
            low=mask&-mask
            small|=low
            mask^=low
        expect=(x,small,x,mask) if axis else (small,y,mask,y)
        require((X,Y,Z,W)==expect,"different policy or membership")
        if not oracle.test(idx,X,Y):add(idx,X,Y)
        if not oracle.test(idx,Z,W):add(idx,Z,W)
    require(not active and oracle.work==rec["directional_visits"] and
         oracle.queries==rec["rechecks"]==len(table)+2*rec["cuts"],"incomplete or incorrect costs")


def guarantees(n,s,curve,shape,name):
    """All live roots are already paid and dirty here, so n <= s."""
    if name not in ("Paired","Largest") or n==0:return 0
    v=prod(shape)
    R=n*v
    require(n<=s<=R and curve[0]==R,"wrong initial size")
    count=0
    for b,a in enumerate(curve.tolist()):
        e=b+n-s
        if e<=0:continue
        g=R-a
        if name=="Largest":
            d=2 if all(not n&(n-1) for n in shape) else 3
            require(d*s*g>=min(d*s*(R-s),R*min(e,s)),"largest guarantee")
        else:
            require(g>=R-s or (3*s*g>=R*e if e<=s else (e+2*s)*g>=R*e),"P1 size guarantee")
            # When an unsplit dirty root is still present, the direct lower bound e*N/3 applies.
            require(g>=R-s or 3*g>=e*v or
                    ((5*s+e)*g>=2*e*R if 6*e<=5*s else 7*g>=2*R),"P1 paired guarantee")
        count+=1
    return count


def verdict(folder,shape,table,rel,name,rec):
    path=folder/(name+".gz")
    raw=gzip.decompress(path.read_bytes())
    require(path.stat().st_size==rec["bytes"] and sha256(raw).hexdigest()==rec["artifact"],"archive")
    curve=replay.charge(shape,rel,raw)
    require(len(curve)==rec["cuts"]+1 and rec["terminal"]==curve[-1] and
            sha256(curve).hexdigest()==rec["trace"],"decision path")
    if name in checker.METHODS:checker.verify_method(folder,shape,table,name,rec)
    else:ordered(shape,table,name,rec,raw)
    s=sum(x.bit_count() for t in rel for x in t)
    require(curve[-1]==s,"final support")
    ver=guarantees(len(table),s,curve,shape,name)
    return curve,ver
