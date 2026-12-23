"""Exact signed sums on bounded residuals and small controls. No class labels."""
from .io import need,require,encode,digest
from .io import units
from .rules import MAX_UNDECIDED,MAX_TYPES,MAX_WORDS
from .scalar import evaluate
import numpy as np
from math import comb


def peak_bytes(f):
    raw=f.s.view(np.uint32)
    val=units(int(raw[-1,f.q]),weight=False)
    result=bytearray()
    for m in range(f.v):
        for i in range(f.k-1):val=max(val,units(int(raw[i,m]),weight=False))
        if m>=f.q:result+=val.to_bytes(24,"little",signed=True)
    return bytes(result)


def batches(k,q,m,n):
    for places in range(1<<(k-1)):
        if places.bit_count()!=n:continue
        for start in range(0,m**n,4096):
            index=np.arange(start,min(start+4096,m**n),dtype=np.int64)
            x=np.full((len(index),k),m,np.uint8)
            low=np.zeros(len(index),np.uint64)
            x[:,-1]=q
            for i in range(k-1):
                if places>>i&1:
                    x[:,i]=index%m
                    index=index//m
                    low|=np.uint64(1)<<x[:,i].astype(np.uint64)
            if n==0:low[:]=1  # virtual one-point alphabet only inside recovery
            yield x,low


def classify(prices,x,m):
    total=prices[0,x[:,0]].copy()
    for i in reversed(range(1,x.shape[1])):total+=prices[i,x[:,i]]
    total[:,:,m]=0
    total[:,0,m]=16
    result=(total[:,0].min(axis=1)>=16).astype(np.int8)
    bad=total[:,1].max(axis=1)>=16
    need(not (result&bad).any(),"contradictory signs")
    result[bad]=-1
    return result


def residual(prices,k,key):
    q,m,n=key
    vol=comb(k-1,n)*m**n
    require(vol<=MAX_WORDS and m<=63 and n<=4,"residual volume")
    J,K=set(),set()
    pending={}
    signs=[0,0,0]
    for x,h in batches(k,q,m,n):
        out=classify(prices,x,m)
        signs[0]+=int((out==1).sum())
        signs[1]+=int((out==-1).sum())
        signs[2]+=int((out==0).sum())
        require(signs[2]<=MAX_UNDECIDED,"undecided overflow")
        J.update(np.unique(h[out!=1]).tolist())
        K.update(np.unique(h[out==-1]).tolist())
        require(len(J)<=MAX_TYPES,"too many distinct obstacles")
        for i in np.flatnonzero(out==0).tolist():
            pending.setdefault(int(h[i]),[]).append(tuple(x[i].tolist()))
    for seqs in pending.values():
        seqs.sort()
        need(len(seqs)==len(set(seqs)),"duplicate undecided input")
    need(sum(signs)==vol and K<=J and J-K<=pending.keys(),"incomplete local signs")
    rep=[sorted(J),sorted(K),[[t,pending[t]] for t in sorted(pending)]]
    return J,K,pending,signs,digest(encode(rep))


def tiny(model,f,q,proof):
    # Deliberately exhaustive signed-table check, only V<=12 and K<=5.
    v,k=f.v,f.k
    out=np.zeros((v,k,v+1,2),np.uint64)
    for m in range(q,v):
        table=model.prices(f,m)
        for n in range(1 if m==0 else k-int(q<m)):
            badtypes=set()
            inverse=[]
            if n:
                for j in (2,4,6):
                    order=range(m) if j==2 else proof[m,n,:m,j-1].tolist()
                    inv=np.full(v,-1,np.int16)
                    for idx,t in enumerate(order):inv[t]=idx
                    inverse.append(inv)
            for x,tags in batches(k,q,m,n):
                result=classify(table,x,m)
                if n:
                    for j,inv in enumerate(inverse):
                        rank=inv[x[:,:-1]].max(axis=1)
                        need((rank>=0).all(),"missing low")
                        need(not (proof[m,n,rank,2*j+2] & (result!=1)).any(),"positive rank invalid")
                else:need(not proof[m,0,0,2] or result[0]==1,"single point invalid")
                badtypes.update(np.unique(tags[result<0]).tolist())
            out[m,n,v,0]=int(bool(badtypes))
            if n:
                B=[i for i in range(m) if 1<<i in badtypes]
                for t in range(m):
                    mask=1<<t if t in B else sum(1<<b for b in B if (1<<b|1<<t) in badtypes)
                    out[m,n,t,0]=mask
    return out


def sign_point(w,seq):
    """The first maximizing rival is part of a deterministic label record."""
    need(len(seq)==w.k and all(type(t) is int and 0<=t<w.v for t in seq),"bad input")
    m=max(seq)
    y=evaluate(w.ints,[seq])[0]
    j=max((i for i in range(w.v) if i!=m),key=y.__getitem__)
    sign=1 if y[m]>y[j] else 2 if y[m]<y[j] else 0
    mark=digest(b"".join(int(v).to_bytes(40,"little",signed=True) for v in y))
    return [list(seq),j,sign,mark]
