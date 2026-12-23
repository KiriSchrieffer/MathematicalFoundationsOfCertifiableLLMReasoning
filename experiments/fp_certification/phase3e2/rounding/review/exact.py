"""Independent formulas for two dyadic progressions.

No imports from the production solver. Inputs use ordinary Python tuples
(lo, hi, step), with both endpoints on the lattice. scale converts raw
integer units to units of the smallest positive binary32 value.
"""
from bisect import bisect_right
from fractions import Fraction as Q
from functools import lru_cache
from itertools import chain

I=1<<149
MAX=((1<<24)-1)<<253


def need(flag,reason="invalid progression"):
    if not flag:
        raise ValueError(reason)


def validate(a,scale):
    l,h,s=a
    need(type(scale) is int and scale>0 and not scale&(scale-1),"scale")
    need(all(type(x) is int for x in a) and -MAX*scale<=l<=h<=MAX*scale and
         s>0 and not s&(s-1) and (h-l)%s==0)


def opposite(a):
    return -a[1],-a[0],a[2]


def step(x,scale=1):
    return 1<<max(0,(abs(x)//scale).bit_length()-24)


def rounded(x,scale=1):
    need(abs(x)<=MAX*scale,"unsafe rounded input")
    w=step(x,scale)
    return w*round(Q(x,w*scale))


def _window(a,l,h):
    v,z,s=a
    p=max(l,v)
    q=min(h,z)
    p+=((v-p)%s)
    q-=((q-v)%s)
    return None if p>q else (p,q)


def _limits(raw,center,left,right):
    residue=raw[0]-center
    return left+(residue-left)%raw[2],right-(right-residue)%raw[2]


def _best_orbit(x,y,l,h,G):
    """Uniform cells with centers in the raw interval [l,h]."""
    if l>h:
        return
    L=max(2*G,x[2],y[2])
    if L==2*G:
        reps=(0,G)
    else:
        coarse=x if x[2]==L else y
        reps=((round(Q(coarse[0]%L,G))*G)%L,)
    for C in reps:
        radius=(G-((C//G)%2))//2
        al,ah=_limits(x,C,-radius,radius)
        bl,bh=_limits(y,C,-radius,radius)
        if ah<al or bh<bl:
            continue
        # Intersect available center locations. Both input grids are
        # invariant under translation by L.
        left=max(l,x[0]-ah,y[0]-bh)
        right=min(h,x[1]-al,y[1]-bl)
        k0=-((C-left)//L)
        k1=(right-C)//L
        if k1<k0:
            continue
        # The clipped objective is a flat plateau between t and v,
        # declining by one per unit outside it. Probe the nearest orbit
        # point on either side of t, including clipping to [k0,k1].
        t=x[1]-ah
        v=y[0]-bl
        slope=(t-C)//L
        for z in (slope,slope+1):
            center=C+L*max(k0,min(z,k1))
            a=min(x[1],center+ah)
            b=max(y[0],center+bl)
            difference=min(x[1]-y[0],ah-bl)-max(0,min(t,v)-center,center-max(t,v))
            need(a-b==difference,"plateau evaluation")
            yield difference,a,b,center


def _ties(x,y,scale):
    lo=max(rounded(x[0],scale),rounded(y[0],scale))
    hi=min(rounded(x[1],scale),rounded(y[1],scale))
    if lo>hi:
        return
    central=(1<<24)-1
    yield from _best_orbit(x,y,max(-central,lo)*scale,min(central,hi)*scale,scale)
    for sign in (1,-1):
        lower,upper=(lo,hi) if sign>0 else (-hi,-lo)
        if upper<=central:
            continue
        g1=max(1,max(0,lower).bit_length()-24)
        g2=upper.bit_length()-24
        for g in range(g1,g2+1):
            U=1<<g
            G=U*scale
            base=(1<<23)*U
            boundary=sign*base*scale
            if lower<=base<=upper:
                left,right=(-G//2,G//4) if sign<0 else (-(G//4),G//2)
                a=_window(x,boundary+left,boundary+right)
                b=_window(y,boundary+left,boundary+right)
                if a is not None and b is not None:
                    yield a[1]-b[0],a[1],b[0],boundary
            l=max(lower,base+U)*scale
            h=min(upper,2*base-U)*scale
            if sign<0:
                l,h=-h,-l
            yield from _best_orbit(x,y,l,h,G)


def maximum_tie(a,b,scale=1):
    """Return signed maximum raw difference and witness. Empty means None."""
    validate(a,scale)
    validate(b,scale)
    chosen=max(_ties(a,b,scale),default=None)
    if chosen is None:
        return None
    gap,p,q,c=chosen
    need(rounded(p,scale)*scale==c==rounded(q,scale)*scale,"invalid tie witness")
    return gap,p,q,c//scale


def raw_lower(a,b,d):
    """Least raw difference meeting the constraint. No rounding invoked."""
    need(type(d) is int and d<=a[1]-b[0],"inconsistent gap")
    if a[2]<b[2]:
        gap,p,q=raw_lower(opposite(b),opposite(a),d)
        return gap,-q,-p
    alignment=d+(a[0]-b[0]-d)%b[2]
    start=max(a[0],alignment+b[0])
    p=start+(a[0]-start)%a[2]
    q=min(b[1],p-alignment)
    return p-q,p,q


@lru_cache(maxsize=4)
def _thresholds(scale):
    """Integer locations of changes of the raw fixed spacing."""
    positive=[scale<<j for j in range(24,277)]
    return tuple([1-x for x in reversed(positive)]+positive)


def _blocks(lo,hi,delta,scale):
    lines=_thresholds(scale)
    pts={lo,hi+1}
    for shift in (0,delta):
        selected=lines[bisect_right(lines,lo-shift):bisect_right(lines,hi-shift)]
        pts.update(shift+x for x in selected)
    cuts=sorted(pts)
    for a,b in zip(cuts,cuts[1:]):
        yield a,b-1


def _pairs(a,b,d,scale):
    """Assume a.step >= b.step; choose largest compatible b per a."""
    gap,x0,y0=raw_lower(a,b,d)
    delta=d+(a[0]-b[0]-d)%b[2]
    cap=b[1]+delta
    if x0>=cap:
        yield x0,b[1]
        return
    if cap<a[1]:
        start=cap+(a[0]-cap)%a[2]
        yield start,b[1]
    for l,r in _blocks(x0,min(a[1],cap),delta,scale):
        pair=_window(a,l,r)
        if pair is None:
            continue
        z,t=pair
        sa=step(z,scale)*scale
        sb=step(z-delta,scale)*scale
        need(step(t,scale)*scale==sa and step(t-delta,scale)*scale==sb,"bad break")
        G=max(sa,sb)
        end=min(t,z+2*G-1)
        # After period reduction the coarser operand can have at most
        # three consecutive rounded values, independently of the other grid.
        shift=0 if sa>=sb else delta
        c0,c1=round(Q(z-shift,G)),round(Q(end-shift,G))
        need(0<=c1-c0<=2,"too many coarse centers")
        for c in range(c0,c1+1):
            radius=(G-c%2)//2
            cut=shift+c*G
            candidates=_window(a,max(z,cut-radius),min(end,cut+radius))
            if candidates is not None:
                picked=candidates[1] if sa>=sb else candidates[0]
                yield picked,picked-delta


def minimum(a,b,d,scale=1):
    """Exact min RN(a)-RN(b) on the constrained pair abstraction."""
    validate(a,scale)
    validate(b,scale)
    need(type(d) is int and d<=a[1]-b[0],"inconsistent gap")
    if a[2]<b[2]:
        z,p,q=minimum(opposite(b),opposite(a),d,scale)
        return z,-q,-p
    values=[]
    for p,q in _pairs(a,b,d,scale):
        need(p-q>=d and _window(a,p,p) and _window(b,q,q),"bad lower witness")
        values.append((rounded(p,scale)-rounded(q,scale),p,q))
    return min(values)
