"""Pay for only a proper suffix of the output projection at exceptional states."""
from . import price,check,suffix
from ..numerics import signed
from ..rounding import transfer as one
from ...phase3c import arithmetic as fp
from ..pipeline import require

I=fp.ONE
J=I*I
AP=one.AP


def shape(base,ctx,j,k):
    m=ctx["info"]["m"]
    q=ctx["info"]["q"]
    require(0<k<=len(base.O) and m!=j,"must preserve some unmaterialized columns")
    delta=[a-b for a,b in zip(base.U[m][:k],base.U[j][:k],strict=True)]
    hidden=ctx["y"][:k]
    A,ea=signed.projection(hidden,base.U[m][:k])
    B,eb=signed.projection(hidden,base.U[j][:k])
    bias=sum(t*w for t,w in zip(base.r[q][:k],delta,strict=True))*I
    error=signed.lower_projection(ctx["ry"][:k],delta)+(ea[0]-eb[1])*I
    W=[sum(w*t for w,t in zip(row[:k],delta,strict=True)) for row in base.matrix]
    return AP(*A,one.stride(A)),AP(*B,one.stride(B)),W,bias+error


def chain(A,B,d,L,R):
    floor=d
    for l,r in zip(L,R,strict=True):
        m,n=AP(A.lo+l,A.hi+l,A.step),AP(B.lo+r,B.hi+r,B.step)
        floor=one.minimum(m,n,floor+l-r)[0]
        a=one.rounded(m,1)
        b=one.rounded(n,1)
        A=AP(*a,one.stride(a))
        B=AP(*b,one.stride(b))
    return floor


def inspect(base,ctx,j,z,k,setup):
    A,B,W,bias=setup
    value=bias+sum(w*t for w,t in zip(W,z,strict=True))
    d=-((-value)//J)
    if k==len(base.O):
        return dict(floor=d,old=d,suffix=None)
    q=ctx["info"]["q"]
    m=ctx["info"]["m"]
    y=[fp.rn(r+fp.dot(z,col)) for col,r in zip(base.O[k:],base.r[q][k:],strict=True)]
    def constants(c):
        return [fp.rn(x*w,I) for x,w in zip(y,base.U[c][k:],strict=True)]
    L=constants(m)
    R=constants(j)
    ordinary=chain(A,B,d,L,R)
    proof=suffix.search(A,B,d,L,R)
    require(proof["value"]>=ordinary and check.verify(A,B,d,L,R,proof),"invalid suffix proof")
    return dict(floor=d,old=ordinary,suffix=proof)
