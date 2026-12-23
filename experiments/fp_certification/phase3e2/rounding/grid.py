"""Exact common rounding-cell gap on two bounded dyadic arithmetic progressions.

All arguments are in units of 2^-149, not host floats or binary64 proxies.
The comparison applies to a final addition having two binary32 operands.
"""
from dataclasses import dataclass
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require,decode

TOP=0x7f7fffff
SIZE=1<<23
FROZEN=1<<300


@dataclass(frozen=True)
class AP:
    lo:int
    hi:int
    step:int

    def __post_init__(self):
        require(type(self.lo) is type(self.hi) is type(self.step) is int and
                -fp.MAX*fp.ONE<=self.lo<=self.hi<=fp.MAX*fp.ONE and self.step>0 and
                not self.step&(self.step-1) and (self.hi-self.lo)%self.step==0,"noncanonical progression")

    def opposite(self):return AP(-self.hi,-self.lo,self.step)

    def within(self,a,b):
        left=max(a,self.lo)
        left+=(self.lo-left)%self.step
        right=min(b,self.hi)
        right-=(right-self.lo)%self.step
        return None if left>right else (left,right)


def _index(x):
    z=fp.rn(x)
    y=abs(z)
    g=max(0,y.bit_length()-24)
    code=(y>>g)+(g<<23)
    return -code if z<0 else code


def _range(j):
    """All integer pre-addition values mapping to the nonnegative payload."""
    if j==0:return 0,0
    x=decode(j)
    a=x+decode(j-1)
    first=(a+1+(j&1))//2
    if j==TOP:return first,fp.MAX
    b=x+decode(j+1)
    last=(b-(j&1))//2
    return first,last


def _active_indices(a,b):
    low=max(0,_index(a.lo),_index(b.lo))
    high=min(_index(a.hi),_index(b.hi))
    if high<low:return
    start=max(0,(low>>23)-1)
    stop=max(0,(high>>23)-1)
    for g in range(start,stop+1):
        # For g=0 both subnormal and first normal binade have unit spacing.
        origin=g*SIZE
        left=max(low,0 if not g else origin+SIZE)
        right=min(high,origin+2*SIZE-1)
        if left>right:continue
        # An exact power of two has a different predecessor gap.
        if g and left==origin+SIZE:
            yield left
            left+=1
        if right<left:continue
        step=1<<g
        big=max(a.step,b.step)
        if big<=2*step:
            coords=(0,1)
            span=2
        else:
            pivot=a if a.step>=b.step else b
            span=big//step
            q,r=divmod(pivot.lo%big,step)
            if 2*r>step or (2*r==step and q%2):q+=1
            coords=((q+origin)%span,)
        for phase in coords:
            first=left+(phase-left)%span
            if first>right:continue
            last=right-(right-phase)%span
            yield first
            if last>first:yield last
            if last>first+span:yield first+span


def maximum_tie(a,b):
    """Return (max A-B at a tie, attaining A, attaining B, payload, tested bins).

    If no tie exists return None for all but the last field.
    """
    require(max(abs(a.lo),a.hi,abs(b.lo),b.hi)<=fp.MAX,"addition range")
    best=None
    visits=0
    for x,y,orientation in ((a,b,1),(b.opposite(),a.opposite(),-1)):
        for j in _active_indices(x,y):
            visits+=1
            rg=_range(j)
            both=x.within(*rg),y.within(*rg)
            if None in both:continue
            p,q=both[0][1],both[1][0]
            item=(p-q,p,q,j) if orientation==1 else (p-q,-q,-p,-j)
            if best is None or item[0]>best[0]:best=item
    return (*(best if best is not None else (None,)*4),visits)


def ceilclass(d,a,b):
    require(type(d) is int,"need integer gap lower bound")
    return d+(a.lo-b.lo-d)%min(a.step,b.step)


def minimum_gap(d,a,b):
    """Least attainable raw difference >= d in two finite dyadic grids."""
    require(type(d) is int and d<=a.hi-b.lo,"inconsistent gap")
    if a.step<b.step:return minimum_gap(d,b.opposite(),a.opposite())
    left=a.within(d+b.lo,a.hi)[0]
    right=b.within(b.lo,left-d)[1]
    return left-right


def strict(d,a,b):
    """Complete decision for the nonempty abstract set A-B>=d."""
    lower=minimum_gap(d,a,b)
    bound=maximum_tie(a,b)
    return dict(proves=bool(lower>0 and (bound[0] is None or lower>bound[0])),
                minimum=lower,exclusion=bound[0],attaining=bound[1:4],visits=bound[4])
