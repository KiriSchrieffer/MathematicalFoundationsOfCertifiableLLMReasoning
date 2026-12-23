"""Checker does not import proof construction. All comparisons on the submitted mask."""
import math
import numpy as np
from verification.brute import direct_logits

def check_groups(w,mask,failed,guard=1.e-10):
    e,p,q,k,v,o,u=(w[x].astype(float) for x in "EPQKVOU")
    size,d=e.shape
    length=len(p)
    assert mask.dtype==bool and mask.shape==(size,size,length,size)
    # Every failure must be outside the union. Check individual token membership,
    # including arbitrary non-contiguous sets and the n=0 sentinel.
    if len(failed):
        m=failed.max(1)
        low=failed[:,:-1]<m[:,None]
        n=low.sum(1)
        a=failed[:,-1]
        member=(mask[a[:,None],m[:,None],n[:,None],failed[:,:-1]]|~low).all(1)
        assert not np.where(n,member,mask[a,m,0,m]).any(),"accepted failed sequence"
    # Clear the positive denominator. Bound each token separately, then maximize
    # the sum over sets of n slots by sorting their signed incremental costs.
    oq=((e+p[-1])@q)/math.sqrt(d)
    key=oq@(e@k).T
    pos=oq@(p@k).T
    key=np.exp(key-key.max(1,keepdims=True))
    pos=np.exp(pos-pos[:,-1:])
    assert (key>0).all() and np.isfinite(pos).all()
    slots=np.sort(pos[:,:-1],axis=1)
    sums=slots.sum(1)
    readout=(e@v)@o@u
    loc=(p@v)@o@u
    skip=(e+p[-1])@u
    accepted=population=groups=0
    for m in range(size):
        assert not mask[m+1:,m].any() and not mask[:m,m,-1].any()
        assert not mask[:,m,0,:m].any() and not mask[:,m,0,m+1:].any()
        assert not mask[:,m,1:,m:].any()
        idx=np.arange(size)!=m
        col=lambda a:a[:,idx]-a[:,m:m+1]
        base=col(skip[:m+1])
        ov=col(readout[:m+1])+col(loc).max(0)
        assert base.shape[-1]==size-1
        # n=0 has exactly one sequence per query. No relaxation is needed.
        first=mask[:m+1,m,0,m]
        vals=(key[:m+1,m]*sums[:m+1])[:,None]
        qmass=key.diagonal()[:m+1,None]
        margin=base+(vals*ov[m]+qmass*ov)/(vals+qmass)
        assert (margin[first]<-guard).all()
        accepted+=int(first.sum())
        groups+=int(first.sum())
        population+=m+1
        if m==0: continue
        pessim=base.max(1)[:,None]+guard+ov.max(1)[None,:]
        contrib=pessim*key[:m+1,:m+1]
        fixed=contrib.diagonal()+sums[:m+1]*contrib[:,m]
        for n in range(1,length):
            ok=mask[:m+1,m,n,:m]
            delta=np.where(ok,contrib[:,:m],-np.inf).max(1)-contrib[:,m]
            add=np.where(delta>0,slots[:m+1,-n:].sum(1),slots[:m+1,:n].sum(1))
            # Avoid cancellation when all prefix slots are non-max.
            if n==length-1:
                worst=contrib[m,m]+sums[m]*np.where(ok[m],contrib[m,:m],-np.inf).max()
                assert worst<0
            else:
                assert (fixed+delta*add<0).all(),(m,n)
            counts=ok.sum(1).tolist()
            groups+=sum(x>0 for x in counts)
            accepted+=sum(x**n for x in counts)*math.comb(length-1,n)
            population+=(m+1 if n<length-1 else 1)*math.comb(length-1,n)*m**n
    assert population==size**length and accepted<=population
    return dict(total=population,accepted=accepted,groups=groups,failed_members=0)

def sample(w,rng_seed,N):
    v,k=len(w['E']),len(w['P'])
    rng=np.random.default_rng(rng_seed)
    x=rng.integers(v,size=(N,k))
    e,p,q,a,b,o,u=(w[t].astype(float) for t in "EPQKVOU")
    mat=(e+p[-1])@q@a.T/np.sqrt(q.shape[1])
    s=mat@e.T
    r=mat@p.T
    eu=(e+p[-1])@u
    ev=e@b@o@u
    pv=p@b@o@u
    pred=[]
    shift_changes=0
    error=0.
    for y in np.array_split(x,math.ceil(N/1024)):
        last=y[:,-1]
        token=s[last[:,None],y]
        scores=token+r[last]
        def forward(z):
            weights=np.exp(z-z.max(1,keepdims=True))
            return eu[last]+(weights[:,None,:]@(ev[y]+pv))[:,0]/weights.sum(1)[:,None]
        ans=forward(scores)
        pred.append(ans.argmax(1))
        shift_changes+=int((forward(token).argmax(1)!=pred[-1]).sum())
        if len(pred)==1:
            error=float(abs(ans-direct_logits(w,y)).max())
            assert error<1.e-9
    wrong=np.concatenate(pred)!=x.max(1)
    z=1.95996398454
    acc=1-wrong.mean()
    center=(acc+z*z/(2*N))/(1+z*z/N)
    rad=z*math.sqrt(acc*(1-acc)/N+z*z/(4*N*N))/(1+z*z/N)
    return dict(accuracy=float(acc),wilson95=[center-rad,center+rad],total=N,correct=int(N-wrong.sum()),
                seed=rng_seed,max_logit_error=error,shift_changes=shift_changes,examples=x[wrong][:3].tolist()),x[wrong]
