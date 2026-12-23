"""T3 fixture maker using the reviewed explicit construction and analytic rank formula."""
import numpy as np
from math import isqrt
from ...phase3f.pilot.geometry import rank_two_loss,rectangle_loss
from ..rankcheck.rules import SCHEMA,GRAPH,KERNEL,AXIS
from .emit import Network,pack,stream,put


def example(folder,m,s):
    if not (2<=m<=62 and 1<=s<=m//2):raise ValueError("template parameters")
    d=4
    while d<m+2:d*=4
    v=m+1
    E=np.zeros((v,d),np.float32)
    E[np.arange(v),np.arange(v)]=1
    P=np.zeros((3,d),np.float32)
    P[0,m+1]=1
    Q=np.zeros((d,d),np.float32)
    Q[m,0]=isqrt(d)
    K=np.zeros_like(Q)
    K[:s,0]=1
    U=np.zeros((d,v),np.float32)
    U[:m,:m]=-6
    U[m+1,:m]=3
    for t in range(s):U[t,t]=U[t+s,t]=-2
    V=np.eye(d,dtype=np.float32)
    raw=pack(dict(E=E,P=P,Q=Q,K=K,V=V,O=V,U=U))
    w=Network(raw)
    put(folder/"model.f32",raw)
    left=[m*m-rank_two_loss(m,s,b) for b in range(2*s+1)]
    right=[m*m-rectangle_loss(m,s,b) for b in range(2*s+1)]
    threshold=next(z for z in range(2*s,3*s+1)
                 if all(2*p*p+(s-p)**2+2*(z-2*s)*(s-p)>=s*s for p in range(s+1)))
    with stream(folder/"pair.t3",32768) as f:
        f.row(["T",SCHEMA,GRAPH,KERNEL,AXIS,[3,v,d],w.raw,w.grid,[m,m,2]])
        f.row(["D",s,[[i,s+i] for i in range(s)]])
        f.row(["T3",left,right,threshold,int(left[1]>right[1]),
               int(all(right[b]-left[b]==2*s*s for b in range(2,2*s+1,2)))])
        code=f.seal()
    return w.raw,code
