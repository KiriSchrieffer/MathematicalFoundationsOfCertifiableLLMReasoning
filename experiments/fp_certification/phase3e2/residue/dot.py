"""Exact extremal ordered dot residual on an independent finite product.

Large domains may hit the specified state cap. The theorem is not a bound
on state count independent of exponent spread.
"""
from ...phase3c import arithmetic as fp
from ..numerics.signed import step,spacing
from ..pipeline import require

I=fp.ONE


def schedule(inputs,weights):
    l=h=0
    shifts=[]
    bounds=[(0,0)]
    for values,w in zip(inputs,weights,strict=True):
        a,b=sorted([min(values)*w,max(values)*w])
        x,y=l+fp.rn(a,I),h+fp.rn(b,I)
        high=spacing(max(-x,y))
        shifts.append(high*2 if high==step(x,y) else 0)
        l,h=fp.rn(x),fp.rn(y)
        bounds.append((l,h))
    p=1
    for i in reversed(range(len(shifts))):
        v=shifts[i]
        shifts[i]=p
        p=max(p,v) if p and v else 0
    return shifts,bounds


class CapacityError(ArithmeticError):
    pass


def solve(inputs,weights,cap=16384,ops=500000):
    """Return minimum/maximum (ordered product sum minus real sum) * I^2.

    On a pair, use the target minus rival residuals. The representatives
    stored in a bucket are reachable without respect to its cost bounds.
    """
    require(len(weights) in (1,2) and all(len(x)==len(inputs) for x in weights)
        and len(inputs)>0 and all(len(r)>0 for r in inputs),"bad dot shape")
    n=len(weights)
    signs=(1,) if n==1 else (1,-1)
    specs=[schedule(inputs,w) for w in weights]
    states={():((0,)*n,0,0)}
    sizes=[]
    work=0
    for i,(row,coefs) in enumerate(zip(inputs,zip(*weights,strict=True),strict=True)):
        current={}
        mod=tuple(a[i] for a,b in specs)
        work+=len(states)*len(row)
        if work>ops:raise CapacityError("transition cap")
        scaled=sum(c*s for c,s in zip(coefs,signs,strict=True))
        products=[(tuple(fp.rn(t*c,I) for c in coefs),t*scaled) for t in row]
        for old,prior,top in states.values():
            for add,ideal in products:
                z=tuple(fp.rn(x+y) for x,y in zip(old,add,strict=True))
                delta=sum((x-y)*s for x,y,s in zip(z,old,signs,strict=True))*I-ideal
                key=tuple((v%r if r else v) for v,r in zip(z,mod,strict=True))
                a,b=prior+delta,top+delta
                if key in current:
                    ref,left,right=current[key]
                    current[key]=(ref,min(left,a),max(right,b))
                else:
                    current[key]=(z,a,b)
                    if len(current)>cap:raise CapacityError("state cap")
        states=current
        sizes.append(len(states))
    require(len(states)==1,"empty suffix has only one class")
    _,lo,hi=next(iter(states.values()))
    return (lo,hi),dict(transitions=work,states=sizes,
             exact_prefixes=[a.count(0) for a,b in specs])
