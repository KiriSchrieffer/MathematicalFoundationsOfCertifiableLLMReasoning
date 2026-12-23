"""Sharp RN-gap transfer for two finite dyadic progressions and one directed gap.

All arithmetic is integral. scale=1 for additions and scale=ONE for products.
A witness is for the abstract relation, not necessarily an actual hidden state.
"""
from .grid import AP,ceilclass
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require

I=fp.ONE
STATIC=1<<600


def stride(x):
    lo,hi=x
    if lo==hi:return STATIC
    return 1<<max(0,max(lo,-hi,0).bit_length()-24)


def band(x,k):
    """Grid of RN(x/k) expressed on the original lattice, and last raw point."""
    g=max(0,(abs(x)//k).bit_length()-24)
    step=k<<g
    return step, (-(step<<23) if x<0 and g else (step<<24)-1)


def minimum(a,b,d,scale=1):
    require(scale in (1,I) and type(d) is int and
            max(abs(a.lo),a.hi,abs(b.lo),b.hi)<=fp.MAX*scale,"arithmetic range")
    if a.step<b.step:
        z,x,y,n=minimum(b.opposite(),a.opposite(),d,scale)
        return z,-y,-x,n
    require(a.hi-b.lo>=d,"infeasible raw gap")
    h=ceilclass(d,a,b)
    left=a.within(b.lo+h,a.hi)[0]
    p=a.step
    visited=0
    opt=None
    def point(x):
        nonlocal visited,opt
        y=min(b.hi,x-h)
        require(a.lo<=x<=a.hi and (x-a.lo)%a.step==0 and b.lo<=y<=b.hi and
                (y-b.lo)%b.step==0 and x-y>=d,"invalid boundary witness")
        gap=fp.rn(x,scale)-fp.rn(y,scale)
        visited+=1
        if opt is None or gap<opt[0]:opt=gap,x,y
    # Along the constant B tail, increasing A cannot improve the minimum.
    clipped=a.within(h+b.hi,a.hi)
    if clipped:point(clipped[0])
    right=a.hi if not clipped else clipped[0]-p
    while left<=right:
        u,xend=band(left,scale)
        v,yend=band(left-h,scale)
        last=min(right,xend,yend+h)
        last-=(last-left)%p
        require(last>=left,"empty binade block")
        width=max(u,v)
        # Period 2*width preserves tie parity, and p is a power of two.
        if p>=2*width:point(left)
        else:
            end=min(last,left+2*width-p)
            cursor=left
            offset=0 if u>=v else h
            rounds=0
            while cursor<=end:
                center=fp.rn(cursor-offset,scale)*scale
                require(center%width==0,"wrong output spacing")
                upper=center+width//2-int(width>1 and (center//width)%2)
                limit=min(end,upper+offset)
                limit-=(limit-left)%p
                require(limit>=cursor,"missing coarse interval")
                point(limit if u>=v else cursor)
                cursor=limit+p
                rounds+=1
            require(rounds<=3,"period crossed excessive plateaus")
        left=last+p
    return *opt,visited


def times(x,w):
    low,high=sorted((x[0]*w,x[1]*w))
    jump=STATIC if low==high else stride(x)*(abs(w)&-abs(w))
    return AP(low,high,jump)


def rounded(a,scale):
    return fp.rn(a.lo,scale),fp.rn(a.hi,scale)


def plus(x,y):
    return AP(x[0]+y[0],x[1]+y[1],min(stride(x),stride(y)))


def bound(source,m,j,*,product=True,addition=True,lattice=True,common=True,
          final=True,stronger=None,trace=False):
    """Return a rigorous binary32-grid lower bound for an output gap.

    The optional 'stronger' is a separately certified lower bound on the last
    pre-addition gap, in units 2^-149. It is not read from untrusted data.
    """
    require(len(source)==len(m)==len(j)>=2,"output width")
    s=t=(0,0)
    gap=0
    records=[]
    checked=0
    def use(x):
        return x if lattice else AP(x.lo,x.hi,1)
    for idx,(x,u,v) in enumerate(zip(source,m,j,strict=True)):
        require(x[0]<=x[1] and fp.rn(x[0])==x[0] and fp.rn(x[1])==x[1],"invalid hidden interval")
        a,b=times(x,u),times(x,v)
        shared=min(x[0]*(u-v),x[1]*(u-v)) if common else a.lo-b.hi
        direct,other=rounded(a,I),rounded(b,I)
        if product:
            diff,_,_,n=minimum(use(a),use(b),shared,I)
            checked+=n
        else:
            # Same two elementary lower bounds used by prefix.py.
            from ...phase3d2.half import half
            diff=max(direct[0]-other[1], -((-(shared-half(max(-a.lo,a.hi))-
                                                half(max(-b.lo,b.hi))))//I))
        left,right=use(plus(s,direct)),use(plus(t,other))
        pre=gap+diff
        final_step=(idx+1==len(source))
        if final_step and stronger is not None:pre=max(pre,stronger)
        if idx==0:
            # The product has already been rounded. Relaxing it to a
            # lattice rectangle here would add a fictitious second RN.
            value=diff
            witness=None
        elif addition and (final or not final_step):
            value,p,q,n=minimum(left,right,pre)
            checked+=n
            witness=(p,q)
        else:
            from ...phase3d2.half import half
            h1=half(max(-left.lo,left.hi)*I)
            h2=half(max(-right.lo,right.hi)*I)
            value=-((-(I*pre-h1-h2))//I)
            witness=None
        if trace:records.append((diff,pre,value,witness,left,right))
        gap=value
        if not final_step:
            s,t=rounded(left,1),rounded(right,1)
    return dict(gap=gap,pre=pre,witness=witness,left=left,right=right,visits=checked,trace=records)
