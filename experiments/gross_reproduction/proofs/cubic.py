"""Appendix E. Array order for the certificate is [q,m,n,t], n excludes q."""
import math
import numpy as np

def paths(w):
    e,p,q,k,v,o,u=(np.asarray(w[x],float) for x in 'EPQKVOU')
    r=e+p[-1]
    a=(r@q)@k.T
    z=v@o@u
    return a@e.T,a@p.T,r@u,e@z,p@z

def construct(w, debug=False):
    s,b,d,h,j=paths(w)
    v,k=b.shape
    scale=math.sqrt(w['E'].shape[1])
    # extrema for positional mass of n non-max prefix slots
    pos=np.sort(np.exp((b-b[:, -1:])/scale)[:,:-1],axis=1)
    mass=pos.sum(1)
    key=np.exp((s-s.max(1,keepdims=True))/scale)
    if key.min()<1e-200 or not np.isfinite(pos).all(): raise ArithmeticError()
    mask=np.zeros((v,v,k,v),bool)
    detail=np.full(mask.shape,np.nan) if debug else None
    for m in range(v):
        # independent position pessimization, before max over output
        pv=(j-j[:,m,None]).max(0)
        pv[m]=-np.inf
        direct=d[:m+1]-d[:m+1,m,None]
        ev=h[:m+1]-h[:m+1,m,None]
        coef=key[:m+1,m]*mass[:m+1]
        qry=key.diagonal()[:m+1]
        fixed=direct+pv+(coef[:,None]*ev[m]+qry[:,None]*ev)/(coef+qry)[:,None]
        mask[:m+1,m,0,m]=fixed.max(1)<0
        if debug: detail[:m+1,m,0,m]=fixed.max(1)
        if not m: continue
        direct[:,m]=-np.inf
        direct=direct.max(1)
        worst=(ev+pv).max(1)
        for n in range(1,k):
            size=m+1
            lo=pos[:size,:n].sum(1)
            hi=pos[:size,-n:].sum(1)
            bounds=[]
            for z in (lo,hi):
                right=(mass[:size]-z)*key[:size,m] if n<k-1 else np.zeros(size)
                wrong=z[:,None]*key[:size,:m]
                bound=(right*worst[m]+qry*worst)[:,None]+wrong*worst[None,:m]
                bounds.append(direct[:,None]+bound/((right+qry)[:,None]+wrong))
            t=np.maximum(*bounds)
            if n==k-1: t[:m]=np.nan
            mask[:size,m,n,:m]=t<0
            if debug: detail[:size,m,n,:m]=t
    return (mask,detail) if debug else mask

def count(mask):
    k=mask.shape[2]
    sizes=mask.sum(-1)
    total=int(sizes[:,:,0].sum())
    for n in range(1,k):
        freq=np.bincount(sizes[:,:,n].ravel())
        total+=math.comb(k-1,n)*sum(int(f)*t**n for t,f in enumerate(freq))
    return total
