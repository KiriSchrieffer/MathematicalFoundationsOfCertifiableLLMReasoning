"""Exact worst gap after two fixed ordered strings of nearest-even additions.

APs are allowed to include integer-grid points not representable as FP32.
The incoming gap must already be proved for every concrete state.
"""
from ...phase3c import arithmetic as fp
from ..rounding.grid import AP
from ..pipeline import require


def apply(s,seq):
    for a in seq:s=fp.rn(s+a)
    return s


def itinerary(s,seq):
    specs=[]
    for a in seq:
        t=s+a
        g=1<<max(0,abs(t).bit_length()-24)
        end=-(g<<23) if g>1 and t<0 else (g<<24)-1
        specs.append((g,end,a))
        s=fp.rn(t)
    return specs,s


def upper(specs,y=None):
    """Pull back an output cap, intersecting all raw binade upper endpoints."""
    for g,end,a in reversed(specs):
        if y is not None:
            q=y//g
            last=q*g+g//2-int(g>1 and q%2)
            end=min(end,last)
        y=end-a
    return y


def search(A,B,d,left,right):
    """Return the minimum, a realizing abstract pair and a block receipt."""
    require(type(d) is int and A.hi-B.lo>=d and len(left)>0 and len(right)>0 and
       max(-A.lo,A.hi,-B.lo,B.hi)<=fp.MAX,"infeasible or unsupported domain")
    if A.step<B.step:
        z=search(B.opposite(),A.opposite(),d,[-v for v in right],[-v for v in left])
        z["x"],z["y"]=-z["y"],-z["x"]
        z["opposite"]=True
        return z
    for v in (A.lo,A.hi):apply(v,left)
    for v in (B.lo,B.hi):apply(v,right)
    h=d+(A.lo-B.lo-d)%B.step
    first=A.within(B.lo+h,A.hi)[0]
    cap=A.within(B.hi+h,A.hi)
    p=A.step
    last=cap[0]-p if cap else A.hi
    candidates=[]
    blocks=[]
    if cap:candidates.append((apply(cap[0],left)-apply(B.hi,right),cap[0],B.hi))
    while first<=last:
        l,_=itinerary(first,left)
        r,_=itinerary(first-h,right)
        u=max(t[0] for t in l)
        v=max(t[0] for t in r)
        period=2*max(u,v)
        final=min(last,upper(l),upper(r)+h)
        final-=(final-first)%p
        stop=min(final,first+max(p,period)-p)
        ends=[]
        x=first
        while x<=stop:
            limit=upper(l,apply(x,left)) if u>=v else upper(r,apply(x-h,right))+h
            t=min(limit,stop)
            t-=(t-first)%p
            require(t>=x,"empty plateau")
            y=t if u>=v else x
            candidates.append((apply(y,left)-apply(y-h,right),y,y-h))
            ends.append(t)
            x=t+p
        require(1<=len(ends)<=3,"plateau count")
        blocks.append([final,ends])
        first=final+p
    gap,x,y=min(candidates)
    return dict(opposite=False,value=gap,x=x,y=y,blocks=blocks)
