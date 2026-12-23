"""Independent P7 approximation. No phase3e2 predictor or proof import.

Use a matrix product, explicit directional inequalities on retained grids,
and a counted positive mask instead of rank counts and blocked-area subtraction.
No labels or certificate data are accepted.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math

import numpy as np


def require(test,why):
    if not test:
        raise ArithmeticError(why)


def wire(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode("ascii")


def load(raw):
    shapes={"E":(64,32),"P":(4,32),"U":(32,64),**{k:(32,32) for k in "QKVO"}}
    ints={}
    arrays={}
    marks={}
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        require(sorted(z.files)==sorted(shapes),"fields")
        for k,s in shapes.items():
            m=z[k]
            require(m.dtype.str=="<f4" and m.shape==s and np.isfinite(m).all(),"model shape")
            arrays[k]=m.astype(np.float64)
            ints[k]=[[int(float(x)*2**149) for x in row] for row in m.tolist()]
            marks[k]=sha256(m.tobytes()).hexdigest()
    return arrays,sha256(wire(ints)).hexdigest(),marks


def leftover(x,y,truth,signal):
    # First four cuts: upper half for the left child of an odd length.
    # Last four: middle uses the floor; signal uses a current threshold.
    stack=[(list(range(len(x))),list(range(len(y))),0)]
    count=0
    while stack:
        a,b,d=stack.pop()
        values=truth[np.ix_(a,b)]
        live=int(values.sum())
        if live in (0,values.size):
            continue
        if d==8:
            count+=live
            continue
        if d<4 or not signal:
            cut_axis=int(len(b)>len(a))
            chosen=(a,b)[cut_axis]
            split=(len(chosen)+int(d<4))//2
        else:
            best=None
            for i,(domain,score) in enumerate(((a,x),(b,y))):
                if len(domain)<=1:
                    continue
                # A whole row/col is clear if every member beats this rival.
                extra=int(np.count_nonzero(values.all(axis=1-i)))
                ordered=sorted(domain,key=lambda t:(score[t],t))
                spread=score[ordered[-1]]-score[ordered[0]]
                rank=(extra*(len(a) if i else len(b)),spread,len(ordered),-i)
                if best is None or rank>best:
                    cut_axis=i
                    chosen=ordered
                    split=len(domain)-extra if extra else len(domain)//2
                    best=rank
        require(0<split<len(chosen),"empty split")
        for subset in (chosen[:split],chosen[split:]):
            stack.append((a,subset,d+1) if cut_axis else (subset,b,d+1))
    return count


def independent(w):
    unit=2.**-24
    g=(1.+unit)**32-1
    kappa=(1.+unit)**38-1
    emb=w["E"][None,:,:]+w["P"][:,None,:]
    terminal=emb[-1,:,:]
    classes=w["U"]
    logits0=terminal@classes
    values=emb@w["V"]
    out=values@w["O"]@classes
    z=np.abs(values)@np.abs(w["O"])
    abs_signal=z@np.abs(classes)
    abs_read=np.abs(terminal)@np.abs(classes)
    # Different summation primitive from the frozen np.einsum expression.
    S=((terminal@w["Q"])@(emb@w["K"]).reshape(256,32).T).reshape(64,4,64)/math.sqrt(32)
    support=Counter()
    work=Counter()
    for m in range(64):
        h=m+1
        scores=S[:h,:,:h]
        weights=np.exp(scores-scores.max(axis=(1,2),keepdims=True))
        require(np.all(weights>0.),"binary64 underflow")
        skip=logits0[:h,m,None]-logits0[:h]
        base=out[:,:h,m,None]-out[:,:h,:]
        # Score of one option before the denominator division. Frame axes
        # 0 and 1 are prefix slot and query, respectively.
        a=(skip[None,:,None,:]+base[:3,None,:,:])*weights[:,:3,:].transpose(1,0,2)[...,None]
        reduced=a-.01*weights[:,:3,:].transpose(1,0,2)[...,None]
        qlast=weights[np.arange(h),3,np.arange(h)]
        final=(base[3]+skip)*qlast[:,None]
        final_gate=final-.01*qlast[:,None]
        delta=np.abs(classes-classes[:,m,None])
        extra=kappa*(z[:,:h]@delta)+g*(1+kappa)*(abs_signal[:,:h]+abs_signal[:,:h,m,None])
        direct=unit*(np.abs(terminal[:h])@delta)+g*(1+unit)*(abs_read[:h]+abs_read[:h,m,None])
        for anchor in range(3):
            i,j=[pos for pos in range(3) if pos!=anchor]
            dx,dy=int(i<anchor),int(j<anchor)
            if h<=dx or h<=dy:
                continue
            buckets=defaultdict(list)
            cheap=(reduced[i,:,:h-dx].min(axis=1)+reduced[j,:,:h-dy].min(axis=1))
            cheap+=final_gate+reduced[anchor,:,m,:]
            cheap[:,m]=math.inf
            for q,opponent in zip(*np.nonzero(cheap<=0.)):
                buckets[int(q),m].append(int(opponent))
            work["boxes_total"]+=h
            if m>max(dx,dy):
                # Here q=m and the maximum of the three prefix tokens is t<m.
                intervals=np.arange(max(dx,dy),m)
                z0=np.minimum.accumulate(reduced[i,m,:m,:],axis=0)[intervals-dx]
                z1=np.minimum.accumulate(reduced[j,m,:m,:],axis=0)[intervals-dy]
                gate=final_gate[m]+reduced[anchor,m,intervals,:]+z0+z1
                gate[:,m]=math.inf
                for s,opponent in zip(*np.nonzero(gate<=0.)):
                    buckets[m,int(intervals[s])].append(int(opponent))
                work["boxes_total"]+=len(intervals)
            for (q,t),rivals in buckets.items():
                nx,ny=t+1-dx,t+1-dy
                best=None
                counts=np.zeros((3,nx),np.int64)
                work["active_groups"]+=1
                work["active_directions"]+=len(rivals)
                work["explicit_direction_atoms"]+=nx*ny*len(rivals)
                work["active_unique_atoms"]+=nx*ny
                H=weights[q]
                Htotal=qlast[q]+H[anchor,t]+H[i,:nx,None]+H[j,None,:ny]
                for rival in rivals:
                    X=final[q,rival]+a[anchor,q,t,rival]+a[i,q,:nx,rival]
                    Y=a[j,q,:ny,rival]
                    J=X[:,None]+Y[None,:]
                    E=qlast[q]*extra[3,q,rival]+H[anchor,t]*extra[anchor,t,rival]
                    E=E+H[i,:nx,None]*extra[i,:nx,None,rival]+H[j,None,:ny]*extra[j,None,:ny,rival]
                    loss=direct[q,rival]*Htotal+E
                    zero=J<=0.
                    narrow=J<=loss
                    micro=J<=3e-5*Htotal
                    candidate=np.vstack([v.sum(axis=1) for v in (zero,narrow,micro)])
                    np.maximum(counts,candidate,out=counts)
                    wrong=int(zero.sum())
                    low=int(np.count_nonzero((~zero)&(J<=.01*Htotal)))
                    if best is None or (wrong,low,-rival)>best[:3]:
                        best=wrong,low,-rival,X,Y,~zero
                    # These diagnostics do not feed the forecast.
                    work["threshold_ambiguous"]+=int(np.count_nonzero(
                       np.minimum.reduce((abs(J),abs(J-loss),abs(J-3e-5*Htotal),
                                          abs(J-.01*Htotal))) <= 1e-13*Htotal))
                zero,narrow,micro=map(int,counts.sum(axis=1))
                support["proxy_row_narrow"]+=narrow-zero
                support["proxy_row_micro"]+=micro-zero
                if t<m:
                    support["proxy_row_last_narrow"]+=narrow-zero
                    wrong,low,negative_id,X,Y,pos=best
                    if 0<wrong<nx*ny:
                        work["mixed_primary"]+=1
                        support["proxy_primary_middle"]+=leftover(X,Y,pos,False)
                        support["proxy_primary_signal"]+=leftover(X,Y,pos,True)
    return dict(proxy_primary_opportunity=support["proxy_primary_middle"]-support["proxy_primary_signal"],
              numeric_gap=max(0,support["proxy_row_narrow"]-support["proxy_row_micro"]),
              residual_gap=support["proxy_primary_signal"]+support["proxy_row_micro"],
              **{key:support[key] for key in ("proxy_primary_middle","proxy_primary_signal",
                 "proxy_row_narrow","proxy_row_last_narrow","proxy_row_micro")}),dict(work)
