"""Conditional projections, paired with a tie-exclusion margin in the shared-D dual."""
from fractions import Fraction
from collections import Counter
from math import prod
from hashlib import sha256
from ..numerics import signed,dual,prefix,terminal
from ...phase3c import arithmetic as fp
from ...phase3d2 import half
from ..pipeline import require,wire
from .transfer import I,plus,bound
from .grid import AP,maximum_tie
J=I*I


def meet(a,b):
    lo=max(a[0],b[0])
    hi=min(a[1],b[1])
    require(lo<=hi,"unreachable coordinate")
    return lo,hi


def readout(Y,u):
    # Unrounded last addition lies on this lattice. Signed output errors
    # include the half-ULP of that final addition, which is peeled off.
    c=prefix.column(Y,u)
    def actual(pair):
        require(all(x%I==0 for x in pair),"unrounded product in prefix")
        return pair[0]//I,pair[1]//I
    a=plus(actual(c.sums[-1]),actual(c.products[-1]))
    require((a.lo*I,a.hi*I)==c.before[-1],"wrong readout image")
    rad=half.half(max(-a.lo,a.hi)*I)
    lo,hi=signed.projection(Y,u,output=True)[1]
    return a,(lo+rad,hi-rad),rad


def phase(Y,m,j):
    a,p,r=readout(Y,m)
    b,q,s=readout(Y,j)
    cap=maximum_tie(a,b)[0]
    raw=0 if cap is None else max(0,cap)
    unit=maximum_tie(AP(a.lo,a.hi,1),AP(b.lo,b.hi,1))[0]
    other=0 if unit is None else max(0,unit)
    require(0<=raw*I<=other*I<=r+s,"same-cell budget")
    return dict(rad=r+s,pre=p[0]-q[1],joint=raw*I,plain=other*I)


def conditional(base,context,j,axis,columns,k):
    """A joint enclosure, retaining at least one unconditioned O column."""
    z=signed.focus_z(base,context,axis,k)
    z=[meet(a,b) for a,b in zip(z,context["z"],strict=True)]
    y=context["y"].copy()
    errors=context["ry"].copy()
    q=context["info"]["q"]
    for h in columns:
        skip=base.r[q][h]
        (lo,hi),(el,eh)=signed.projection(z,base.O[h])
        al,ah=signed._add_error(lo,hi,skip,skip)
        y[h]=meet(y[h],(fp.rn(lo+skip),fp.rn(hi+skip)))
        errors[h]=meet(errors[h],(el+al,eh+ah))
    m=context["info"]["m"]
    delta=[x-r for x,r in zip(base.U[m],base.U[j],strict=True)]
    old=signed.lower_projection(context["ry"],delta)
    gain=(signed.lower_projection(errors,delta)-old)*I
    require(gain>=0,"negative conditional gain")
    return y,gain


def value(terms,intercept,box,base):
    allowed=dual.solve(terms,intercept,box["dmin"],box["dmax"],base.ends,base.scale)
    lam=allowed.multiplier
    # Evaluate the certificate by a direct four-corner calculation, independent of the hull search.
    checked=[]
    for D in (box["dmin"],box["dmax"]):
        for k in (0,1):
            result=D*(intercept-lam)
            for i,row in enumerate(terms):
                result+=min(h*b+D*c+lam*Fraction(h*base.ends[i][k],base.scale) for h,b,c in row)
            checked.append(result)
    require(allowed.value==min(checked),"dual witness")
    z=allowed.value
    return dict(bound=[z.numerator,z.denominator],lambda_pair=[lam.numerator,lam.denominator],
                positive=z>0,floor40=(z<<40)//(I**5) if type(z) is int else (z*(1<<40))//I**5)


def solve(base,ctx,j,how_many,policy="span"):
    """All changes enter the same selected layer; no summing of incompatible conditionings."""
    box=ctx["info"]
    m=box["m"]
    require(0<=how_many<len(base.O),"must retain some common output columns")
    selected,which=signed.select(base,ctx,j,how_many)
    require(policy in ("span","prefix","reverse"),"projection order")
    if policy=="prefix":which=list(range(how_many))
    if policy=="reverse":which=list(range(len(base.O)-how_many,len(base.O)))
    require(selected is not None,"expected a multi-token cell")
    layers,alpha=signed.terms(base,ctx,j)
    global_phase=phase(ctx["y"],base.U[m],base.U[j])
    original=global_phase["pre"]-global_phase["rad"]
    require(original==ctx["target_err"][0]-signed.projection(ctx["y"],base.U[j],output=True)[1][1],
            "global output normalization")
    shifts=[]
    evidence=[]
    for index,(h,b,prior) in enumerate(layers[selected]):
        Y,gain=conditional(base,ctx,j,selected,which,index)
        local=phase(Y,base.U[m],base.U[j]) if which else global_phase
        pre=max(local["pre"],global_phase["pre"])
        rad=min(local["rad"],global_phase["rad"])
        tie=min(local["joint"],global_phase["joint"])
        plain=min(local["plain"],global_phase["plain"])
        # The alternative scores certify the implication "positive ⇒ win".
        # In the common-cell versions they need not bound the rounded logit gap.
        adjust=dict(S=0,O=gain,signed=gain+(pre-rad-original)*J,
                    phase=gain+(pre-tie-original)*J,continuous=gain+(pre-plain-original)*J,
                    no_output_error_update=gain+(global_phase["pre"]-tie-original)*J,
                    no_O_error_update=(pre-tie-original)*J,
                    pooled=(global_phase["rad"]-global_phase["joint"])*J)
        require(min(adjust.values())>=0 and adjust["phase"]>=max(adjust.values()),"incompatible signals")
        shifts.append(adjust)
        evidence.append(dict(y=sha256(wire(Y)).hexdigest(),var=sum(l!=r for l,r in Y),gain=gain,
                      pre=pre,rad=rad,cap=tie,continuous=plain))
    records={}
    cache={}
    for label in shifts[0]:
        amounts=tuple(t[label] for t in shifts)
        if amounts not in cache:
            candidate=layers.copy()
            candidate[selected]=[(h,b,c+change) for (h,b,c),change in zip(layers[selected],amounts,strict=True)]
            cache[amounts]=value(candidate,alpha,box,base)
        records[label]=cache[amounts]
    return dict(axis=selected,columns=which,options=evidence,results=records,global_phase=global_phase,
                dual_solves=len(cache))
