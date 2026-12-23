"""Explicit integer-weight realizations of abstract incidence patterns on graph F."""
from fractions import Fraction
from itertools import product
from math import prod

from experiments.fp_certification.phase3c.arithmetic import ONE as I, forward
from experiments.fp_certification.phase3c.checker import Kernel, dot
from .frontier import solve


def _model(n,m,dim=32,v=64):
    if not (1<=n and 1<=m and n+m+2<=v<=64 and 1<=dim<=32):
        raise ValueError("dimensions outside proven range")
    W=dict(E=[[0]*dim for _ in range(v)],P=[[0]*dim for _ in range(4)],
           Q=[[0]*dim for _ in range(dim)],K=[[0]*dim for _ in range(dim)],
           O=[[I*int(i==j) for i in range(dim)] for j in range(dim)],
           V=[[I*int(i==j) for i in range(dim)] for j in range(dim)],
           U=[[0]*v for _ in range(dim)])
    W["U"][0][-1]=I
    return W, [list(range(n)),list(range(n,n+m)),[v-2],[v-1]]


def staircase(n,cuts,dim=32,v=64):
    """Row i (zero-based) passes column j iff i >= cuts[j]."""
    w,axes=_model(n,len(cuts),dim,v)
    for t in axes[0]:
        w["E"][t][0]=2*(t+1)*I
    for t,c in zip(axes[1],cuts,strict=True):
        if not 0<=c<=n:
            raise ValueError("invalid staircase cutoff")
        w["E"][t][0]=-(2*c+1)*I
    return w,axes


def needle(n,m,i,j,dim=32,v=64):
    """Only edge (i,j) is positive. All thresholds have the same amplitude."""
    w,axes=_model(n,m,dim,v)
    w["E"][axes[0][i]][0]=2*I
    for token in axes[1]:
        w["E"][token][0]=-3*I
    w["E"][axes[1][j]][0]=-I
    return w,axes


def arbitrary(rows,m,dim=32,v=64):
    """Exactly the binary matrix encoded in row masks, n<=dim-1."""
    n=len(rows)
    if n>=dim or any(t<0 or t>=1<<m for t in rows):
        raise ValueError("invalid row mask or latent width")
    w,axes=_model(n,m,dim,v)
    w["E"][v-2][0]=I
    for i,mask in enumerate(rows):
        w["E"][i][i+1]=-2*I
        w["U"][0][i],w["U"][i+1][i]=I,-I
        for j,token in enumerate(axes[1]):
            w["E"][token][i+1]=(1+2*(mask>>j&1))*I
    return w,axes


def diagonal(n,dim=32,v=64):
    """Two active directions suffice for n incomparable disjoint rows."""
    w,axes=_model(n,n,dim,v)
    if dim<2:
        raise ValueError("width < 2")
    w["E"][v-2][0]=I
    for i in range(n):
        w["E"][i][1]=2*i*I
        w["E"][n+i][1]=-2*i*I
    w["U"][1][0]=I
    w["U"][1][1]=-I
    return w,axes


def verify(w,axes,rows):
    """Full exact F4, independently rounded 44-bit projection and actual forward."""
    k=Kernel(w)
    target=axes[3][0]
    alpha=k.alpha(target,target)
    scale=k.coeff[0]*I**2
    Q=1<<44
    width=len(w["E"])-1
    g=[]
    for i,opts in enumerate(axes):
        costs=[]
        pl,ph=k.ends[i]
        dl=(pl*Q)>>k.shift
        dh=-((-ph*Q)>>k.shift)
        for t in opts:
            beta=k.beta(target,i,t)
            values=[]
            for j,(delta,_,_) in enumerate(k.direction(target)):
                a=k.coeff[0]*dot(k.r[target],delta)
                af,c=divmod(alpha[i][j],ph if alpha[i][j]<0 else pl)
                if c:
                    raise ArithmeticError("nonintegral coefficient")
                b=k.coeff[4]*dot(k.vo[i][t],delta)
                bf,c=divmod(beta[j],1<<k.shift)
                if c:
                    raise ArithmeticError("nonintegral value")
                agrid=(a*Q)//scale+((af-a)*Q)//scale
                bgrid=(b*Q)//scale+((bf-b)*Q)//scale
                score=agrid*(dl if agrid>=0 else dh)//Q+bgrid
                exact=alpha[i][j]+beta[j]
                if exact*Q < score*(scale<<k.shift):
                    raise ArithmeticError("unsafe projection")
                values.append((score,exact))
            costs.append(values)
        g.append(costs)
    h=[[(c[0]+a[0]+b[0]) for c,a,b in zip(row,g[2][0],g[3][0],strict=True)] for row in g[0]]
    y=[[e[0] for e in row] for row in g[1]]
    if solve(h,y)["rows"]!=rows:
        raise ArithmeticError("projection differs from target mask")
    for i,j in product(range(len(axes[0])),range(len(axes[1]))):
        good=bool((rows[i]>>j)&1)
        minimum=min(sum(g[r][choice][rival][1] for r,choice in enumerate((i,j,0,0)))
                    for rival in range(width))
        x=[axes[0][i],axes[1][j],*axes[2],*axes[3]]
        logits=forward(w,x)
        if (minimum>0)!=good or (logits[-1]>max(logits[:-1]))!=good:
            raise ArithmeticError("incorrect realization")
    return prod(map(len,axes))
