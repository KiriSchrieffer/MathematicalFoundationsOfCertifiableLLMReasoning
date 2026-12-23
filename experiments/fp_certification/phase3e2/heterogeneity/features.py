"""Weight-only heterogeneity predictors. No F0, certificates, masks or data files.

Directional events are counted separately for each competitor in an approximate
real additive model. The approximation is never a proof of a floating result.
"""
import math
import numpy as np

SHAPES={"E":(64,32),"P":(4,32),"Q":(32,32),"K":(32,32),"V":(32,32),"O":(32,32),"U":(32,64)}
U=2.**-24
GD=(1+U)**32-1
KAP=(1+U)**38-1
BAND=0.01


def matrices(w):
    if not isinstance(w,dict) or set(w)!=set(SHAPES):
        raise ValueError("requires exactly E,P,Q,K,V,O,U integer grid matrices")
    a={}
    for key,shape in SHAPES.items():
        table=w[key]
        if not all(type(t) is int and abs(t)<=((1<<24)-1)<<253
                   and not t % (1<<max(0,abs(t).bit_length()-24)) for row in table for t in row):
            raise ValueError("not an exact binary32 grid integer")
        x=np.ldexp(np.asarray(table,dtype=np.float64),-149)
        if x.shape!=shape: raise ValueError("4-64-32 shapes required")
        a[key]=x
    return a


def parameters(a):
    # Binary64 front-end summaries. No ordered binary32 forward pass.
    e,p,q,k,v,o,u=(a[key] for key in SHAPES)
    x=p[:,None,:]+e[None,:,:]
    r=x[3]
    s=np.einsum("qi,pti->qpt",r@q,x@k)/math.sqrt(32.)
    b=x@v
    signal=b@o@u
    z=abs(b)@abs(o)
    direct=r@u
    return s,signal,direct,z


def structural(a,pars):
    s,signal,direct,z=pars
    out={"scale_"+key:float(np.sqrt(np.mean(x*x))) for key,x in a.items()}
    split=np.diff(s,axis=-1).mean(1)
    diagonal=s[np.arange(64),3,np.arange(64)]
    # Query self protection against any strictly lower prefix. Skip token zero.
    nearest=(diagonal[1:]-s[1:,:3,:].max(1)[:,:-1].diagonal())
    lower=np.maximum.accumulate(s[:,:3].max(1),axis=1)[1:,:-1].diagonal()
    protect=diagonal[1:]-lower
    copy=signal.mean(0)
    self_margin=copy.diagonal()-np.where(np.eye(64,dtype=bool),-np.inf,copy).max(1)
    rout=direct.diagonal()-np.where(np.eye(64,dtype=bool),-np.inf,direct).max(1)
    out.update(scale_abs_vou=float((z@abs(a["U"])).mean()),
               scale_readout=float(direct.std()),
               att_gap=float(split.mean()),att_std=float(split.std()),
               att_bad=int((split<0).sum()),att_pos=float(np.ptp(s,axis=1).mean()),
               att_nearest=float(nearest.min()),att_self=float(protect.mean()),
               att_tail=float(protect.min()),att_weak=int((protect<1).sum()),
               copy_gap=float(self_margin.mean()),copy_tail=float(self_margin.min()),
               copy_sd=float(self_margin.std()),copy_direct=float(rout.mean()))
    return out


def directions(s,signal,direct,z,u):
    """Yield risky single-rival two-axis boxes, without an axis product.

    Each pair (query, target) is split by the first slot attaining the
    largest prefix token t. For query < target we have t=target. Otherwise
    t is any token <= target. These are disjoint *before* counting rivals.
    """
    mag=z@abs(u)
    # R = |r| |U|, used in the small residual error term by the caller.
    for m in range(64):
        n=m+1
        a=direct[:n,m:m+1]-direct[:n]
        b=signal[:,:n,m:m+1]-signal[:,:n]
        # Unnormalized weights relative to a common per-query shift.
        score=s[:n,:,:n]
        h=np.exp(score-score.max((1,2),keepdims=True))
        if h.min()<=0:raise ArithmeticError("proxy exponent range exceeds binary64")
        last=h[np.arange(n),3,np.arange(n)]
        last_part=last[:,None]*(a+b[3])
        delta=abs(u[:,m:m+1]-u)
        E=KAP*(z[:,:n]@delta)+GD*(1+KAP)*(mag[:,:n,m:m+1]+mag[:,:n])
        approx=[h[:,i,:,None]*(a[:,None,:]+b[i]) for i in range(3)]
        band=[approx[i]-BAND*h[:,i,:,None] for i in range(3)]
        floor=[np.minimum.accumulate(arr[m],axis=0) for arr in band]
        all_min=[arr.min(1) for arr in band]
        excl_min=[arr[:,:m].min(1) if m else np.full_like(a,np.inf) for arr in band]
        rest=last_part-BAND*last[:,None]
        for i,(ix,iy) in enumerate(((1,2),(0,2),(0,1))):
            lx=int(ix<i)
            ly=int(iy<i)
            bound=(rest+band[i][:,m]+(excl_min if lx else all_min)[ix]+(excl_min if ly else all_min)[iy])
            bound[:,m]=np.inf
            qrows,js=np.where(bound<=0.)
            pairs=[(int(q),m,int(j)) for q,j in zip(qrows,js,strict=True)]
            if m>0:
                # query = target; t strictly smaller. Remove t=0 if i>0.
                start=int(i>0)
                tlist=np.arange(start,m)
                small=rest[m]+band[i][m,start:m]+floor[ix][tlist-lx]+floor[iy][tlist-ly]
                small[:,m]=np.inf
                ts,js=np.where(small<=0.)
                pairs.extend((m,int(t)+start,int(j)) for t,j in zip(ts,js,strict=True))
            for q,t,j in pairs:
                nx=t+1-lx
                ny=t+1-ly
                # G = x+y is the single directional weighted real surrogate.
                # W = hx+hy is the positive denominator of the same surrogate.
                base=last_part[q,j]+approx[i][q,t,j]
                x=base+approx[ix][q,:nx,j]
                y=approx[iy][q,:ny,j]
                hx=last[q]+h[q,i,t]+h[q,ix,:nx]
                hy=h[q,iy,:ny]
                ex=last[q]*E[3,q,j]+h[q,i,t]*E[i,t,j]+h[q,ix,:nx]*E[ix,:nx,j]
                ey=hy*E[iy,:ny,j]
                yield q,m,i,t,j,ix,iy,x,y,hx,hy,ex,ey


def count(x,y):
    """Number of x+y <= 0 via sorted ranks, including ties."""
    return int(np.searchsorted(np.sort(y),-x,side="right").sum())


def signal_loss(x,y,depth):
    """Blocked mass of a single-rival, real-arithmetic axis selector."""
    x=sorted(x)
    y=sorted(y)
    from bisect import bisect_right
    total=0
    pending=[(x,y,depth)]
    while pending:
        a,b,d=pending.pop()
        if a[0]+b[0]>0:continue
        if not d or a[-1]+b[-1]<=0:
            total+=len(a)*len(b)
            continue
        aa=bisect_right(a,-b[0])
        bb=bisect_right(b,-a[0])
        if (len(a)>1 and (len(b)==1 or
                ((len(a)-aa)*len(b),a[-1]-a[0],len(a))>=
                ((len(b)-bb)*len(a),b[-1]-b[0],len(b)))):
            if aa<len(a):
                pending.append((a[:aa],b,d-1))
            else:
                h=len(a)//2
                pending.extend(((a[:h],b,d-1),(a[h:],b,d-1)))
        elif bb<len(b):
            pending.append((a,b[:bb],d-1))
        else:
            h=len(b)//2
            pending.extend(((a,b[:h],d-1),(a,b[h:],d-1)))
    return total


def mixing(x,y,wrong):
    """Blocked positives on a threshold relation. Geometry, not actual H/F4."""
    # Lists are faster on these short axes than thousands of tiny NumPy calls.
    x,y=x.tolist(),y.tolist()
    pending=[(x,y,0)]
    middle=signal=coarse=partial=0
    while pending:
        a,b,d=pending.pop()
        if min(a)+min(b)>0:continue
        n=len(a)*len(b)
        if max(a)+max(b)<=0:
            middle+=n
            if d<=4:
                signal+=n
                coarse+=n
            continue
        if d==4:
            coarse+=n
            partial+=1
            signal+=signal_loss(a,b,4)
        if d==8:
            middle+=n
            continue
        # Outside uses ceil; subsequent middle tree uses floor.
        if len(a)>=len(b):
            h=(len(a)+int(d<4))//2
            pending.extend(((a[:h],b,d+1),(a[h:],b,d+1)))
        else:
            h=(len(b)+int(d<4))//2
            pending.extend(((a,b[:h],d+1),(a,b[h:],d+1)))
    if not (wrong<=min(middle,signal)<=max(middle,signal)<=coarse):
        raise ArithmeticError("directional partition consistency")
    return (coarse-wrong,middle-wrong,signal-wrong,partial)


def features(w):
    a=matrices(w)
    pars=parameters(a)
    f=structural(a,pars)
    # A very small additional term for direct residuals.
    abs_r=abs(a["E"]+a["P"][3])
    abs_read=abs_r@abs(a["U"])
    names=("boxes","directions","fail","low","band","narrow","tiny","recoverable",
           "coarse","middle","signal","partial","opportunity","mixed","last_fail",
           "last_low","last_narrow","last_tiny","last_recoverable",
           "primary_middle","primary_coarse","primary_signal","primary_opportunity",
           "primary_mixed","primary_partial","primary_fail","primary_low",
           "row_fail","row_tiny","row_narrow","row_low","row_recoverable",
           "row_last_fail","row_last_low","row_last_narrow","row_last_tiny",
           "row_ambiguity","row_last_ambiguity","row_last_recoverable",
           "row_near","row_micro","row_fine")
    out={k:0 for k in names}
    previous=None
    def finalize():
        if previous is None:return
        wrong,low,c,mid,sig,partial=winner
        out["boxes"]+=1
        out["primary_fail"]+=wrong
        out["primary_low"]+=low
        out["primary_middle"]+=mid
        out["primary_signal"]+=sig
        out["primary_coarse"]+=c
        out["primary_mixed"]+=int(c>0)
        out["primary_partial"]+=partial
        worst=np.maximum.reduce(buffer)
        neg,narrow,tiny,low,near,micro,fine=map(int,worst.sum(1))
        pos=narrow-neg
        ambiguity=int(np.minimum(ny,np.sum([v[0] for v in buffer],axis=0)).sum())-neg
        out["row_fail"]+=neg
        out["row_narrow"]+=pos
        out["row_tiny"]+=tiny-neg
        out["row_low"]+=low-neg
        out["row_near"]+=near-neg
        out["row_micro"]+=micro-neg
        out["row_fine"]+=fine-neg
        out["row_recoverable"]+=max(0,narrow-tiny)
        out["row_ambiguity"]+=ambiguity
        if previous[3]<previous[1]:
            out["row_last_fail"]+=neg
            out["row_last_low"]+=low-neg
            out["row_last_narrow"]+=pos
            out["row_last_tiny"]+=tiny-neg
            out["row_last_recoverable"]+=max(0,narrow-tiny)
            out["row_last_ambiguity"]+=ambiguity
    for q,m,i,t,j,ix,iy,x,y,hx,hy,ex,ey in directions(*pars,a["U"]):
        block=(q,m,i,t)
        if block!=previous:
            finalize()
            previous=block
            winner=(-1,0,0,0,0,0)
            buffer=[]
            ny=len(y)
        out["directions"]+=1
        c=GD*(1+U)*(abs_read[q,m]+abs_read[q,j])+U*(
                abs_r[q]@abs(a["U"][:,m]-a["U"][:,j]))
        def ranks(x,y):
            return np.searchsorted(np.sort(y),-x,side="right")
        r=np.asarray((ranks(x,y),ranks(x-ex-c*hx,y-ey-c*hy),
                      ranks(x-1.2e-5*hx,y-1.2e-5*hy),ranks(x-BAND*hx,y-BAND*hy),
                      ranks(x-5e-4*hx,y-5e-4*hy),ranks(x-3.0e-5*hx,y-3.0e-5*hy),
                      ranks(x-5e-6*hx,y-5e-6*hy)))
        buffer.append(r)
        wrong,narrow,tiny,low=map(int,r[:4].sum(axis=1))
        narrow-=wrong
        tiny-=wrong
        low-=wrong
        wide=count(x+1.2e-5*hx,y+1.2e-5*hy)
        out["fail"]+=wrong
        out["low"]+=low
        out["narrow"]+=narrow
        out["tiny"]+=tiny
        out["band"]+=wrong-wide+tiny
        out["recoverable"]+=max(0,narrow-tiny)
        geo=(0,0,0,0)
        if t<m:
            out["last_fail"]+=wrong
            out["last_low"]+=low
            out["last_narrow"]+=narrow
            out["last_tiny"]+=tiny
            out["last_recoverable"]+=max(0,narrow-tiny)
            if 0<wrong<len(x)*len(y):
                out["mixed"]+=1
                geo=mixing(x,y,wrong)
                c,middle,sig,partial=geo
                out["coarse"]+=c
                out["middle"]+=middle
                out["signal"]+=sig
                out["partial"]+=partial
        if (wrong,low)>winner[:2]:
            winner=(wrong,low,*geo)
    finalize()
    out["primary_opportunity"]=out["primary_middle"]-out["primary_signal"]
    out["opportunity"]=out["middle"]-out["signal"]
    f.update({"proxy_"+k:int(value) for k,value in out.items()})
    if any(not math.isfinite(x) for x in f.values()):raise ArithmeticError("nonfinite predictor")
    return f
