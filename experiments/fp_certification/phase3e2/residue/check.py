"""Verify short suffix min certificates by monotone slab bounds only."""
from ...phase3c import arithmetic as fp
from ..pipeline import require


def calc(x,values):
    for z in values:x=fp.rn(x+z)
    return x


def period(lo,hi,values):
    stride=1
    for z in values:
        lo+=z
        hi+=z
        small=max(0,lo,-hi)
        big=max(-lo,hi)
        g=1<<max(0,big.bit_length()-24)
        require(g==1 or small>=g*(1<<23),"nonuniform spacing")
        stride=max(stride,2*g)
        lo,hi=fp.rn(lo),fp.rn(hi)
    return stride


def verify(A,B,d,L,R,doc):
    require(type(doc) is dict and set(doc)=={"value","x","y","opposite","blocks"} and
            all(type(doc[k]) is int for k in ("x","y","value")) and
            type(doc["blocks"]) is list and type(doc["opposite"]) is bool and
            doc["opposite"]==(A.step<B.step) and L and R and type(d) is int,
            "invalid proof header")
    require(all(type(u) is int for seq in (L,R) for u in seq),"constants")
    x,y,z=doc["x"],doc["y"],doc["value"]
    def inside(t,S):return S.lo<=t<=S.hi and (t-S.lo)%S.step==0
    for X,seq in ((A,L),(B,R)):
        require(max(abs(X.lo),abs(X.hi))<=fp.MAX,"bad range")
        calc(X.lo,seq)
        calc(X.hi,seq)
    require(inside(x,A) and inside(y,B) and x-y>=d and calc(x,L)-calc(y,R)==z,"realizer")
    if A.step<B.step:A,B,L,R=B.opposite(),A.opposite(),[-t for t in R],[-t for t in L]
    p=A.step
    start=A.lo+p*max(0,(d+B.lo-A.lo+p-1)//p)
    def mate(v):return min(B.hi,B.lo+(v-d-B.lo)//B.step*B.step)
    shift=start-mate(start)
    for rec in doc["blocks"]:
        require(type(rec) is list and len(rec)==2,"block")
        end,slabs=rec
        require(type(end) is int and start<=end and inside(end,A) and mate(end)==end-shift
                and mate(end)<B.hi and type(slabs) is list and 1<=len(slabs)<=3,"bad block")
        here=start
        for t in slabs:
            require(type(t) is int and inside(t,A) and here<=t<=end and
                    calc(here,L)-calc(mate(t),R)>=z,"insufficient bound on interval")
            here=t+p
        if here<=end:
            u=period(start,end,L)
            v=period(mate(start),mate(end),R)
            require((here-start)%u==0 and (here-start)%v==0,"invalid repetition")
        start=end+p
    if start<=A.hi:
        require(mate(start)==B.hi and calc(start,L)-calc(B.hi,R)>=z,"uncovered tail")
    return True
