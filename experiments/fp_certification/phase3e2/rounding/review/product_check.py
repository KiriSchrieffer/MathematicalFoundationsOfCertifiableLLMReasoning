"""Independent minimum proof for a common y, via modular preimage counts.

This module uses neither the product solver nor the original AP transfer.
The checker scans raw exponent runs and verifies absence of a strictly better
point by summing independent residue indicators. All operations are integral.
"""
from .... import preflight as ref

I=ref.ONE
MAX=((1<<24)-1)<<253


def _require(test):
    if not test:
        raise ValueError("invalid product witness or arithmetic range")


def _sum(n,a,b,m):
    """Reciprocal count via positive levels of the LAST function value."""
    if not n:
        return 0
    if a<0:
        return _sum(n,-a,b+a*(n-1),m)
    q,s=divmod(a,m)
    r,t=divmod(b,m)
    initial=n*(n-1)//2*q+n*r
    z=(s*(n-1)+t)//m
    if not z:
        return initial
    return initial+n*z-_sum(z,m,m-t+s-1,s)


def _run_end(x,c,grid):
    """Return current raw rounding pitch, and last integer y at that pitch."""
    if not c:
        return grid,MAX
    n=abs(c)
    pitch=grid<<max(0,(abs(x)*n//grid).bit_length()-24)
    if x<0 and pitch>grid:
        return pitch,-(((pitch<<23)+n-1)//n)
    return pitch,((pitch<<24)-1)//n


def _ranges(l,h,a,b):
    current=l
    while current<=h:
        delta,left=_run_end(current,1,1)
        first,center=_run_end(current,a,I)
        second,right=_run_end(current,b,I)
        top=min(left,center,right,h)
        _require(top>=current)
        n=(top-current)//delta+1
        yield current,n,delta,first,second
        last=current+(n-1)*delta
        positive=last+1 if last<0 else last
        jump=1<<max(0,abs(positive).bit_length()-24)
        current=last+jump


def _count(y,n,step,w,v,a,b,threshold):
    """Split 2ay mod 4w into the three RNE arcs, no rounding-index search."""
    if w<v:
        return _count(y,n,step,v,w,-b,-a,threshold)
    level=(threshold*I)//v
    ratio=w//v
    M=4*w
    start=2*a*y
    slope=2*a*step
    inc=2*(a-b)*step
    total=0
    for p,lo,hi in ((0,0,w),(1,w+1,3*w-1),(2,3*w,4*w-1)):
        # On arc p, the residue r must also satisfy r >= d+inc*i.
        d=2*(a-b)*y+(2*ratio*p-2*level-1)*v+(ratio*p-level)%2
        # Cut the index line at the first integer on each side of a bound.
        cuts={0,n}
        if inc:
            for edge in (lo,hi):
                k=(edge-d)//inc
                for t in (k,k+1):
                    if 0<t<n:
                        cuts.add(t)
        positions=sorted(cuts)
        for L,E in zip(positions,positions[1:]):
            size=E-L
            f=d+inc*L
            if f>hi:
                _require(d+inc*(E-1)>hi)
                continue
            raw=start+slope*L
            if f<=lo:
                _require(d+inc*(E-1)<=lo)
                lower=_sum(size,slope,raw-lo,M)
            else:
                _require(lo<d+inc*(E-1)<=hi)
                lower=_sum(size,slope-inc,raw-f,M)
            upper=_sum(size,slope,raw-hi-1,M)
            total+=lower-upper
    _require(0<=total<=n)
    return total


def count_product_at_most(l,h,w1,w2,threshold):
    """Number of binary32 y with directed output gap <= threshold, in grid units."""
    _require(all(type(v) is int and abs(v)<=MAX and ref.rn(v)==v for v in (l,h,w1,w2)))
    _require(type(threshold) is int and l<=h and max(abs(l),abs(h))*max(abs(w1),abs(w2))<=MAX*I)
    return sum(_count(x,n,s,a,b,w1,w2,threshold) for x,n,s,a,b in _ranges(l,h,w1,w2))


def verify_product(l,h,w1,w2,proof):
    val=proof.value
    y=proof.witness
    _require(type(val) is int and type(y) is int and l<=y<=h and ref.rn(y)==y)
    _require(ref.rn(y*w1,I)-ref.rn(y*w2,I)==val)
    _require(count_product_at_most(l,h,w1,w2,val-1)==0)
    return True
