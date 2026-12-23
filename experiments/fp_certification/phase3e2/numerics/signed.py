"""Conditional signed local errors and denominator-consistency dual.

The only enumerations are over individual axes or small one-coordinate
lattice intervals. This file never enumerates complete input tuples.
"""
from . import dual
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require,dot
from ...phase3d2.half import half


I = fp.ONE
J = I * I
Z = J * J
MAX_STEPS = 12


def spacing(x):
    """Minimum spacing at magnitude |x|, in binary32 grid units."""
    return 1 << max(0,abs(x).bit_length()-24)


def step(lo,hi):
    """Each represented input in [lo,hi] lies on this grid."""
    return spacing(max(lo,-hi,0))


def coefficient(interval,a):
    l,h=interval
    return (l*a,h*a) if a>=0 else (h*a,l*a)


def lower_projection(intervals,col):
    return sum((l if k>=0 else r)*k for (l,r),k in zip(intervals,col,strict=True))


def _add_error(lo,hi,x,y):
    """Signed sum residual (I^-2 units).

    Enclose exact pre-round sums by a lattice interval. Within a single
    binade the rounding residual is periodic, piecewise decreasing, and
    only the lattice points next to each midpoint can supply extra extrema.
    """
    a=lo+x
    b=hi+y
    mag=max(-a,b)
    require(mag<=fp.MAX,"addition range")
    if mag <= 1<<23:
        return 0,0
    if a==b:
        value=(fp.rn(a)-a)*I
        return value,value
    grid=spacing(mag)
    bound=grid*I//2
    if step(a,b)!=grid:
        return -bound,bound
    increments=[]
    if lo<hi:
        increments.append(step(lo,hi))
    if x<y:
        increments.append(step(x,y))
    change=min(increments)
    period=2*grid
    samples=[a,b]
    if change<period:
        for mid in (grid//2,grid+grid//2):
            # First point on or above midpoint, and one to each side.
            diff=(mid-a)%period
            offset=-((-diff)//change)
            n=period//change
            for ix in (offset-1,offset,offset+1):
                p=a+(ix%n)*change
                if p<=b:
                    samples.append(p)
    vals=[(fp.rn(p)-p)*I for p in samples]
    return min(vals),max(vals)


def _mul_error(l,h,w):
    """Exact if the enclosing one-coordinate lattice has <=13 points."""
    a,b=coefficient((l,h),w)
    radius=half(max(-a,b))
    low=fp.rn(a,I)
    high=fp.rn(b,I)
    if low==high:
        return low*I-b,high*I-a
    stride=step(l,h)
    if h-l<=MAX_STEPS*stride:
        vals=[fp.rn(x*w,I)*I-x*w for x in range(l,h+1,stride)]
        return min(vals),max(vals)
    return -radius,radius


def projection(source,col, *, output=False):
    """Rounded partial range and signed local error interval.

    When output=True, do not round the last addition. For one coordinate
    also avoid the only multiplication. Return range None in this mode.
    """
    lo=hi=elo=ehi=0
    d=len(source)
    for r,((x,y),w) in enumerate(zip(source,col,strict=True)):
        a,b=coefficient((x,y),w)
        if d==1 and output:
            radius=half(max(-a,b))
            return None,(-radius,radius)
        l,h=_mul_error(x,y,w)
        elo+=l
        ehi+=h
        u,v=fp.rn(a,I),fp.rn(b,I)
        if r:
            if output and r+1==d:
                radius=half(max(-(lo+u),hi+v)*I)
                return None,(elo-radius,ehi+radius)
            l,h=_add_error(lo,hi,u,v)
            elo+=l
            ehi+=h
        lo,hi=fp.rn(lo+u),fp.rn(hi+v)
    return (lo,hi),(elo,ehi)


def _conditional(den_min,den_max,slot,h):
    l=r=0
    for i,(small,big) in enumerate(zip(den_min,den_max,strict=True)):
        l=fp.rn(l+(h if slot==i else small))
        r=fp.rn(r+(h if slot==i else big))
    return l,r


def _product(h,value,dl,dh,prior):
    # p = RN(h/D), a = RN(p*v), error = a - h*v/D.
    p0,p1=fp.rn(h*I,dh),fp.rn(h*I,dl)
    a,b=coefficient((p0,p1),value)
    m0,m1=fp.rn(a,I),fp.rn(b,I)
    raw=h*I*value
    c0=raw//(dh if raw>=0 else dl)
    c1=-((-raw)//(dl if raw>=0 else dh))
    e0=max(-prior,m0*I-c1)
    e1=min(prior,m1*I-c0)
    # Preserve the sign of the multiplication's own error even for
    # uncertain rounded divisions. A second enclosure, never weaker.
    u=half(-((-h*J)//dl))
    l,r=_mul_error(p0,p1,value)
    shift=-((-u*abs(value))//I)
    e0=max(e0,l-shift)
    e1=min(e1,r+shift)
    require(e0<=e1,"inconsistent product enclosure")
    return m0,m1,e0,e1


def make(base,axes,info):
    """Build a common hidden-state enclosure and signed error tables."""
    k=base.k
    d=len(base.O)
    h=info["h"]
    lo=list(map(min,h))
    hi=list(map(max,h))
    z=[(0,0)]*d
    terms=[]
    for i,axis in enumerate(axes):
        new=[]
        errors=[]
        for col,t in enumerate(axis):
            dl,dh=_conditional(lo,hi,i,h[i][col])
            local=[]
            for a,value in enumerate(base.v[i][t]):
                u,v,l,r=_product(h[i][col],value,dl,dh,info["terms"][i][col][a])
                prev=z[a]
                if i:
                    neg,pos=_add_error(*prev,u,v)
                    l+=neg
                    r+=pos
                local.append((fp.rn(prev[0]+u),fp.rn(prev[1]+v),l,r))
            new.append(local)
            errors.append([(l,r) for _,_,l,r in local])
        z=[(min(x[0] for x in column),max(x[1] for x in column))
           for column in zip(*new,strict=True)]
        terms.append(errors)
    y=[]
    ry=[]
    for skip,col in zip(base.r[info["q"]],base.O,strict=True):
        (x0,x1),(e0,e1)=projection(z,col)
        l,r=_add_error(x0,x1,skip,skip)
        y.append((fp.rn(x0+skip),fp.rn(x1+skip)))
        ry.append((e0+l,e1+r))
    require(all(a<=l<=r<=b for (a,b),(l,r) in zip(info["z"],z,strict=True)),
            "z not contained")
    require(all(a<=l<=r<=b for (a,b),(l,r) in zip(info["y"],y,strict=True)),
            "y not contained")
    return dict(axes=axes,z=z,errs=terms,y=y,ry=ry,info=info,
                target_err=projection(y,base.U[info["m"]],output=True)[1])


def terms(base,context,j):
    info=context["info"]
    m,q=info["m"],info["q"]
    rival=projection(context["y"],base.U[j],output=True)[1]
    delta=[x-y for x,y in zip(base.U[m],base.U[j],strict=True)]
    direction=[dot(row,delta) for row in base.matrix]
    output=context["target_err"][0]-rival[1]
    fixed=dot(base.r[q],delta)*J+lower_projection(context["ry"],delta)*I+output*J
    axes=[]
    for i,opts in enumerate(context["axes"]):
        axes.append([(h,dot(base.v[i][t],direction)*I,lower_projection(err,direction))
                     for t,h,err in zip(opts,info["h"][i],context["errs"][i],strict=True)])
    return axes,fixed


def score(base,context,j):
    """Exact lower hull solver. All raw quantities are rational I^-5 units."""
    axes,alpha=terms(base,context,j)
    info=context["info"]
    return dual.solve(axes,alpha,info["dmin"],info["dmax"],base.ends,base.scale)


def select(base,context,j,budget):
    """Deterministic anchor and a *proper* subset of output-projection columns."""
    info=context["info"]
    m=info["m"]
    delta=[x-y for x,y in zip(base.U[m],base.U[j],strict=True)]
    spans=[(high-low)*abs(a) for (low,high),a in zip(context["ry"],delta,strict=True)]
    columns=sorted(range(len(spans)),key=lambda i:(-spans[i],i))[:budget]
    anchor=max((i for i,choices in enumerate(context["axes"]) if len(choices)>1),
               key=lambda i:(max(info["h"][i])-min(info["h"][i]),
                             -len(context["axes"][i]),-i),default=None)
    return anchor,columns


def focus_z(base,context,anchor,option):
    """Only z intervals with the given anchor token fixed. No readout here."""
    hh=context["info"]["h"]
    low=list(map(min,hh))
    high=list(map(max,hh))
    low[anchor]=high[anchor]=hh[anchor][option]
    z=[(0,0)]*len(base.O)
    for i,axis in enumerate(context["axes"]):
        pairs=[]
        for index,t in enumerate(axis):
            if i==anchor and index!=option:
                continue
            h=hh[i][index]
            dl,dh=_conditional(low,high,i,h)
            p=fp.rn(h*I,dh),fp.rn(h*I,dl)
            pairs.append((p,base.v[i][t]))
        for c,(l,u) in enumerate(z):
            prods=[coefficient(p,v[c]) for p,v in pairs]
            a=fp.rn(min(x for x,y in prods),I)
            b=fp.rn(max(y for x,y in prods),I)
            z[c]=fp.rn(l+a),fp.rn(u+b)
    return z


def focused_terms(base,context,j,anchor,columns):
    """Pay each local improvement on the same anchor option that realizes it.

    The global readout error bound stays untouched. No complete conditional
    projection is allowed; for every option at least one column stays global.
    """
    axes,alpha=terms(base,context,j)
    require(type(anchor) is int and 0<=anchor<len(axes)
            and len(axes[anchor])>1,"non-variable anchor")
    d=len(base.O)
    require(type(columns) is list and len(set(columns))==len(columns)<d and
            all(type(c) is int and 0<=c<d for c in columns),"invalid projection subset")
    info=context["info"]
    q,m=info["q"],info["m"]
    delta=[x-y for x,y in zip(base.U[m],base.U[j],strict=True)]
    changed=[]
    for option,(h,b,c) in enumerate(axes[anchor]):
        z=focus_z(base,context,anchor,option)
        for k in columns:
            (lo,hi),(a,r)=projection(z,base.O[k])
            skip=base.r[q][k]
            x,y=_add_error(lo,hi,skip,skip)
            local=min((a+x)*delta[k],(r+y)*delta[k])
            old=min(t*delta[k] for t in context["ry"][k])
            # Both hold on this branch. Clamp to the parent if a change
            # of interval arithmetic caused a coarser estimate.
            c+=max(0,local-old)*I
        changed.append((h,b,c))
    axes[anchor]=changed
    return axes,alpha
