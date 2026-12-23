"""Exact minimum of two separately rounded products of ONE binary32 variable.

The three arguments y, u and v are grid integers in units 2^-149. The return
value is in the same units. All operands and every product before rounding
must be within the finite binary32 range. No host floating point or training
files are used. The two public entry points differ only in witness recovery.
"""
from dataclasses import dataclass

I=1<<149
MAX=((1<<24)-1)<<253


@dataclass(frozen=True)
class ProductProof:
    value:int
    witness:int


def _need(ok,why):
    if not ok:
        raise ValueError(why)


def _pitch(x):
    return 1<<max(0,abs(x).bit_length()-24)


def _width(product):
    return 1<<max(149,abs(product).bit_length()-24)


def _mul(x,u):
    v=x*u
    g=_width(v)
    k,r=divmod(v,g)
    return (k+int(2*r>g or (2*r==g and k%2)))*(g//I)


def _valid(l,h,a,b):
    _need(all(type(t) is int and abs(t)<=MAX and t%_pitch(t)==0 for t in (l,h,a,b)),
          "invalid binary32 endpoint or coefficient")
    _need(l<=h and max(abs(l),abs(h))*max(abs(a),abs(b))<=MAX*I,
          "empty domain or unproved finite range")


def _segments(l,h,a,b):
    """Arithmetic y grids with unchanged y, a*y, b*y pitches."""
    low=max(l,-h,0)
    high=max(h,-l)
    cuts={l,h+1}
    for c in (I,abs(a),abs(b)):
        if not c:
            continue
        start=max(24,(low*c//I).bit_length())
        end=(high*c//I).bit_length()
        for e in range(start,end):
            t=((I<<e)+c-1)//c
            if l<t<=h:
                cuts.add(t)
            if l<1-t<=h:
                cuts.add(1-t)
    ordered=sorted(cuts)
    for left,right in zip(ordered,ordered[1:]):
        pitch=_pitch(left)
        x=left+(-left)%pitch
        if x>=right:
            continue
        n=1+(right-1-x)//pitch
        yield x,n,pitch,_width(x*a),_width(x*b)


def _floor_sum(n,m,a,b):
    """Sum floor((a*i+b)/m) for 0<=i<n, including signed a,b."""
    result=0
    while True:
        p,a=divmod(a,m)
        q,b=divmod(b,m)
        result+=p*(n*(n-1)//2)+q*n
        n,b=divmod(a*n+b,m)
        if not n:
            return result
        m,a=a,m


def _clip(lo,hi,p,q):
    """Intersect integral index interval with p*i+q >= 0."""
    if p>0:
        return max(lo,-(q//p)),hi
    if p<0:
        return lo,min(hi,q//(-p))
    return (lo,hi) if q>=0 else (1,0)


def _slab(lo,hi,den,a,b,c,d):
    """Count the integer strip a*i+b <= den*k <= c*i+d, width below den."""
    lo,hi=_clip(lo,hi,c-a,d-b)
    if lo>hi:
        return 0
    n=hi-lo+1
    return n+_floor_sum(n,den,c,d+c*lo)+_floor_sum(n,den,-a,-b-a*lo)


def _count(x,n,s,W,V,a,b,t):
    """Count y=x+i*s for which RN(a*y)-RN(b*y) <= t*(V/I)."""
    R=W//V
    result=0
    p=2*a*s
    q=2*b*s
    for r in (0,1):
        # The coarser rounded quotient is 2*k+r. Both of its round-cell
        # inequalities share the denominator 4W with the competitor test.
        lower=2*a*x-(2*r+1)*W+r
        upper=2*a*x-(2*r-1)*W-r
        other=2*b*x-(2*R*r-2*t-1)*V-((R*r-t)%2)
        left,right=_clip(0,n-1,q-p,other-upper)
        result+=_slab(left,right,4*W,p,lower,p,upper)
        left,right=_clip(0,n-1,p-q,upper-other-1)
        result+=_slab(left,right,4*W,p,lower,q,other)
    _need(0<=result<=n,"invalid strip count")
    return result


def _candidate(x,n,s,W,V,a,b,recover):
    last=x+(n-1)*s
    first=x if a>=b else last
    delta=s if a>=b else -s
    # If W/V >= 4, the raw gap grows by over W/4 per step. No point
    # farther than four steps can improve the nearer endpoint.
    if n<=5 or W>=4*V:
        return min((_mul(t,a)-_mul(t,b),t)
                   for t in (first+k*delta for k in range(min(5,n))))
    # W/V in {1,2}. At most three levels improve the initial candidate.
    v=V//I
    lower=-((W+V-2*(a-b)*first)//(2*V))
    best=_mul(first,a)-_mul(first,b)
    _need(best%v==0 and 0<=best//v-lower<=3,"unexpected local window")
    for threshold in range(lower,best//v):
        if not _count(x,n,s,W,V,a,b,threshold):
            continue
        if not recover:
            return threshold*v,None
        start,end=1,n
        while start<end:
            middle=(start+end)//2
            if _count(x,middle,s,W,V,a,b,threshold):
                end=middle
            else:
                start=middle+1
        y=x+(start-1)*s
        _need(_mul(y,a)-_mul(y,b)==threshold*v,"invalid recovered witness")
        return threshold*v,y
    return best,first


def _solve(l,h,a,b,recover):
    _valid(l,h,a,b)
    if l==h or a==b or a>=0>=b:
        return _mul(l,a)-_mul(l,b),l
    if b>=0>=a:
        return _mul(h,a)-_mul(h,b),h
    if abs(a)<abs(b):
        # Oddness exchanges the columns without changing their directed gap.
        a,b=-b,-a
    best=None
    for x,n,s,W,V in _segments(l,h,a,b):
        value,y=_candidate(x,n,s,W,V,a,b,recover)
        if best is None or value<best[0]:
            best=value,y
    _need(best is not None,"empty representable domain")
    return best


def exact_product(l,h,w1,w2):
    """Exact integer minimum, over all binary32 y in the closed interval."""
    return _solve(l,h,w1,w2,False)[0]


def prove_product(l,h,w1,w2):
    """Also recover an attaining binary32 y for an independent replay."""
    return ProductProof(*_solve(l,h,w1,w2,True))
