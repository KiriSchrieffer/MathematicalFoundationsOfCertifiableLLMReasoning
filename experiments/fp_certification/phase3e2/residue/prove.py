"""Portable relation certificates on precommitted multiple-input groups."""
from math import prod
from time import perf_counter
from ..numerics import signed
from ..pipeline import require,signature
from ...phase3d2.half import Bound
from . import price,partial


def policy(mass):return min(512,4*mass//5)


def direction(base,ctx,j,cap):
    lam,turns=price.corners(base,ctx,j)
    pending,calls=price.candidates(ctx["axes"],turns,cap)
    header=dict(price=[lam.numerator,lam.denominator],rival=j,calls=calls)
    if pending is None:return dict(header,states=None)
    groups={}
    for x in pending:
        v=tuple(price.activate(base,ctx,x))
        groups[v]=groups.get(v,0)+1
    keys=sorted(groups)
    states=[[] for _ in keys]
    if keys:
        for k in range(len(base.O),0,-1):
            setup=partial.shape(base,ctx,j,k)
            for v,out in zip(keys,states,strict=True):
                out.append(partial.inspect(base,ctx,j,v,k,setup))
    return dict(header,states=states,trace=signature(sorted(pending)),
                masses=[groups[v] for v in keys],z=signature(keys))


def many(w,table):
    require(signature(w)==table["source"],"wrong model")
    base=Bound(w)
    items=[]
    for i,g in enumerate(table["groups"]):
        if not g["fixed"]:continue
        axes=g["axes"]
        rivals=[r["rival"] for r in g["obligations"]]
        ctx=signed.make(base,axes,base.envelope(axes))
        cap=policy(prod(map(len,axes)))
        entries=[direction(base,ctx,j,cap) for j in rivals]
        items.append(dict(group=i,identity=signature([axes,rivals]),cap=cap,directions=entries))
    return dict(model=table["source"],body=items)
