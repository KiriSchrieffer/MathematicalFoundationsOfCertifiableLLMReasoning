"""Independent validation of nested prefix sets. Never assume the candidate rule is sound."""
import math
import numpy as np

def exact_group(w,q,m,n,last):
    # Largest wrong-minus-target numerator for each competitor, including
    # position dependence and all placements of exactly n lower tokens.
    e,p,Q,K,V,O,U=(w[t].astype(float) for t in 'EPQKVOU')
    x=e[None,:,:]+p[:,None,:]
    r=x[-1,q]
    s=(x@K)@(r@Q)/math.sqrt(len(r))
    s-=s.max()
    h=(x@V@O+r)@U
    row=h-h[:,:,m,None]+1e-10
    a=np.exp(s[:,:,None])*row
    mx=a[:-1,m]
    dp=np.full((n+1,len(e)),-np.inf)
    dp[0]=a[-1,q]
    for i,high in enumerate(mx):
        nxt=dp+high
        if n:
            low=a[i,:last+1].max(0)
            nxt[1:]=np.maximum(nxt[1:],dp[:-1]+low)
        dp=nxt
    return bool(np.all(np.delete(dp[n],m)<0))

def validate(w,accepted,mask,bad):
    L,v,v2,k=accepted.shape
    assert (L,v2,k)==(100,v,len(w['P'])) and mask.shape==(v,v,k,v)
    assert accepted.dtype==np.uint8 and v==len(w['E'])
    q,m,c=np.indices((v,v,k),dtype=np.int16)
    limit=np.where(q==m,np.where(c==0,1,m),np.where((q<m)&(c>0),m-q,0))
    assert (accepted<=limit).all(), "invalid gap or empty group"
    n=c-(q<m)
    # The union over all 100 strategies is the largest proposed prefix.
    # The size of this prefix is m-min_gap+1. c includes the query.
    bound=np.where(accepted>0,accepted,255).min(0)
    active=bound!=255
    assert not (active&((n<0)|(q>m)|((q!=m)&(m-bound<q))|((n>0)&(bound>m)))).any()
    n=np.maximum(n,0)
    prefix=np.argmin(mask,axis=-1)
    covered=np.where(n==0,mask[q,m,0,m],m-bound<prefix[q,m,n])
    extra=np.argwhere(active&~covered)
    # A different proof may cover groups outside Cubic. Resolve these by
    # full-domain per-class optimization, not by a sampled accuracy comparison.
    safe=np.ones_like(active)
    for key in extra:
        i=tuple(key)
        safe[i]=exact_group(w,int(q[i]),int(m[i]),int(n[i]),int(m[i]-bound[i]))
    if k==4:
        assert bad.shape==(v,v,k)
        # bad gap uses prefix only, except the all-max prefix sentinel.
        failure=active&(bad[q,m,n]>=bound)
        assert not np.any(failure&safe)
    rejected=active&~safe
    # Histogram of groups by (strategy, n, number of allowed tokens).
    # Use Python integers even for the 2^120 input domain.
    code=n*(v+1)+m+1
    bins=k*(v+1)
    pair=np.array([(math.comb(k-1,a)*max(b-1,0)**a,math.comb(k-1,a)*b**a)
                   for a in range(k) for b in range(v+1)],dtype=object)
    def totals(row,keep):
        ids=code-row
        h=np.bincount(ids[keep],minlength=bins)
        indices=np.flatnonzero(h)
        return (h[indices].astype(object)@pair[indices]).tolist() if indices.size else [0,0]
    raw=[]; checked=[]; inclusive=[]
    for row in accepted:
        keep=row>0
        r=totals(row,keep)
        raw.append(r[0])
        if rejected.any(): r=totals(row,keep&safe)
        checked.append(r[0])
        inclusive.append(r[1])
        assert 0<=r[0]<=r[1]<=v**k
    return dict(raw_count=raw,checked_count=checked,inclusive_count=inclusive,union_groups=int(active.sum()),
                extra_groups=len(extra),quarantined=np.argwhere(rejected).tolist())
