"""Transfer the shared projection from a verified z box, keeping unconditioned columns."""
from . import polar as p
from ..numerics import signed
from ...phase3c.checker import dot,require

I=p.I
J=I*I


def direct(base,ctx,j,axis,which,k):
    box=ctx["info"]
    m,q=box["m"],box["q"]
    delta=[a-b for a,b in zip(base.U[m],base.U[j],strict=True)]
    direction=[dot(row,delta) for row in base.matrix]
    if axis is None:
        Y=ctx["y"]
        Z=ctx["z"]
        gain=0
    else:
        require(len(which)<len(delta),"at least one column stays global")
        Y,gain=p.conditional(base,ctx,j,axis,which,k)
        Z=[p.meet(a,b) for a,b in zip(signed.focus_z(base,ctx,axis,k),ctx["z"],strict=True)]
    # r and delta are on grid I^-1. Z is also on grid I^-1 and O*delta on
    # grid I^-2. Errors have units I^-2; gain has units I^-4.
    shared=(dot(base.r[q],delta)*I+signed.lower_projection(Z,direction)
            +signed.lower_projection(ctx["ry"],delta))*I+gain
    cap=p.phase(Y,base.U[m],base.U[j])
    pre=shared+cap["pre"]*J
    lower=-((-pre)//(I**3))
    return dict(pre=pre,ceil_grid=lower,rounded=pre-cap["rad"]*J,phase=pre-cap["joint"]*J,
                plain=pre-cap["plain"]*J,variables=sum(l!=h for l,h in Y),gain=gain,
                zwidth=sum(l!=h for l,h in Z),box=cap)


def solve(base,ctx,j,count,policy):
    if policy=="global":
        records=[direct(base,ctx,j,None,[],0)]
        anchor=None
        chosen=[]
    else:
        anchor,chosen=signed.select(base,ctx,j,count)
        require(anchor is not None and policy in ("span","prefix","reverse"),"anchor")
        if policy=="prefix":chosen=list(range(count))
        elif policy=="reverse":chosen=list(range(len(base.O)-count,len(base.O)))
        records=[direct(base,ctx,j,anchor,chosen,i) for i in range(len(ctx["axes"][anchor]))]
    score={k:min(r[k] for r in records) for k in ("rounded","phase","plain","pre")}
    return dict(anchor=anchor,columns=chosen,bounds=score,records=records)
