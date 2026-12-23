"""Independent binary32 row-budget counter and endpoint witness verification."""
import ctypes as ct
from dataclasses import replace
from collections import Counter
from time import perf_counter
from hashlib import sha256
from fractions import Fraction
from itertools import product
from math import prod
import numpy as np
from .cover import deserialize
from ..fast import box,engine as f,packet
from ..pipeline import require,signature,wire
from ...phase3c import arithmetic as fp
from ...phase3c.checker import decode
from ...phase3d2.rebuild import _payload

I=fp.ONE
Q=1<<44


def variants(w,h):
    result=[]
    for row in w["U"]:
        items=[]
        for value in row:
            index=_payload(abs(value))
            if value<0:index=-index
            x=index-h
            y=index+h
            require(max(-x,y)<=0x7f7fffff,"nonfinite weight option")
            lo=(-1 if x<0 else 1)*decode(abs(x))
            hi=(-1 if y<0 else 1)*decode(abs(y))
            require(-4096*I<=lo<=value<=hi<=4096*I,"readout spread")
            items.append((lo,hi))
        result.append(items)
    return result


def reconstruct(lib,w,h,*,scalar=False):
    base=f.prepare(lib,w)
    intervals=variants(w,h)
    t=base.t
    k,v,d=t.k,t.v,t.d
    env=f.sc.Kernel(w) if scalar else f.Projection(w,k,v,d,base.front)
    c=env.coeff
    if scalar:require((env.r,env.scores)==base.front[:2],"independent score grid")
    left=np.array([[u for u,x in r] for r in intervals],dtype=object)
    right=np.array([[x for u,x in r] for r in intervals],dtype=object)
    mass=left+right
    span=right-left
    largest=(abs(mass)+span)//2
    residual=np.array(env.r,dtype=object)
    values=np.array(env.vo,dtype=object).reshape(k*v,d)
    mag=np.asarray(env.z,dtype=object).reshape(k*v,d)
    den=c[0]*I**2
    require(den>0 and not den&(den-1),"denominator")
    a=abs(residual)@largest
    b=mag@largest
    ca=c[1]*a+np.array(c[7:7+d],object)@largest+c[2]*a+np.array(c[7+d:],object)@largest
    ca=-((-(2*ca+c[3])*Q)//(den*2))
    eb=-((-(c[5]*b+c[6]*b)*Q)//den)
    def pair(z,n,penalty,suffix):
        full=z@mass
        tol=abs(z)@span
        lower=(full-tol)*Q//(2*I**n)
        upper=-((-(full+tol)*Q)//(2*I**n))
        x=lower-penalty;y=upper+penalty
        return np.asarray(np.stack((x,y),axis=-1),np.int64).reshape(*suffix,2)
    a=pair(residual,2,ca,(v,v))
    b=pair(values,3,eb,(k,v,v))
    # Fold penalties into these signed signals. No triangle loss can be
    # subtracted a second time. The verifier consumes only a-C and b-E.
    for grid in (a,b):require(-(130*Q)<=grid.min()<=grid.max()<=130*Q,"unsafe endpoint")
    p=np.ascontiguousarray(a[:,:,0,None]-a[:,None,:,1])
    z=np.ascontiguousarray(b[...,0].transpose(2,0,1)[...,None]-b[None,...,1])
    for grid in (p,z):require(-(130*Q)<=grid.min()<=grid.max()<=130*Q,"unsafe direction")
    parts=(p,z,np.zeros_like(p),np.zeros_like(z),t.parts[4],np.ascontiguousarray(p.swapaxes(1,2)),
           np.ascontiguousarray(z.swapaxes(0,3)),a,b)
    ptr=(ct.c_void_p*len(parts))(*(a.ctypes.data for a in parts))
    return replace(base,t=replace(t,parts=parts,ptrs=ptr)),intervals


def activation(model,options):
    r,s,vals=model.front
    q=options[-1][0]
    k,v,d=model.t.k,model.t.v,model.t.d
    peaks=[[s[q][i][a] for a in axis] for i,axis in enumerate(options)]
    maxlo=max(min(a) for a in peaks)
    maxhi=max(max(a) for a in peaks)
    weights=[[(fp.exp_neg(fp.rn(c-maxhi)),fp.exp_neg(fp.rn(c-max(maxlo,c)))) for c in x] for x in peaks]
    low=high=0
    for w in weights:
        low=fp.rn(low+min(a for a,b in w))
        high=fp.rn(high+max(b for a,b in w))
    low=max(low,I)
    require(I<=low<=high<=k*I,"bad probability bounds")
    z=[]
    for t in range(d):
        l=h=0
        for i,row in enumerate(weights):
            extremal=[]
            for token,(a,b) in zip(options[i],row,strict=True):
                for p in (fp.rn(a*I,high),fp.rn(b*I,low)):
                    extremal.append(p*vals[i][token][t])
            l=fp.rn(l+fp.rn(min(extremal),I))
            h=fp.rn(h+fp.rn(max(extremal),I))
        z.append((l,h))
    y=[]
    for j,col in enumerate(zip(*model.w["O"],strict=True)):
        lower=[lo if w>=0 else hi for (lo,hi),w in zip(z,col,strict=True)]
        upper=[hi if w>=0 else lo for (lo,hi),w in zip(z,col,strict=True)]
        y.append((fp.rn(fp.dot(lower,col)+r[q][j]),fp.rn(fp.dot(upper,col)+r[q][j])))
    return y


def terms(Y,U,ranges,m,j):
    result=[]
    for i,((l,r),u,b) in enumerate(zip(Y,U,ranges,strict=True)):
        a,b0=b[m]
        c,d=b[j]
        zero=(fp.rn(min(l*u[m],r*u[m]),I),fp.rn(max(l*u[j],r*u[j]),I))
        first=(fp.rn(min(l*a,l*b0,r*a,r*b0),I),fp.rn(max(l*c,l*d,r*c,r*d),I))
        result.append((zero,first))
    return result


def safe_before(table,k):
    """At most k allowed row changes. Retain the best rival at each target."""
    if k<0:return True
    all_a=all_b=0
    for low,high in table:
        all_a=fp.rn(all_a+high[0]);all_b=fp.rn(all_b+high[1])
    if all_a>all_b:return True
    if k>=len(table):return False
    state={0:{0:0}}
    for i,row in enumerate(table):
        options={}
        for price,sums in state.items():
            for alter,(a,b) in enumerate(row):
                if price+alter>k:continue
                opt=options.setdefault(price+alter,{})
                for u,v in sums.items():
                    t=fp.rn(u+a)
                    q=fp.rn(v+b)
                    opt[t]=max(opt.get(t,-fp.MAX-1),q)
        # Direct skyline in reverse order of the second coordinate.
        state={}
        for price,z in options.items():
            best=fp.MAX+1
            kept={}
            for u,v in sorted(z.items(),key=lambda e:(-e[1],e[0])):
                if u<best:
                    kept[u]=v;best=u
            state[price]=kept
        require(sum(map(len,state.values()))<=1_000_000,"verifier width")
    return all(u>v for z in state.values() for u,v in z.items())


def witness(Y,U,ranges,m,j,word):
    left=right=0
    modified=[]
    for i,((l,h),u,row) in enumerate(zip(Y,U,ranges,strict=True)):
        if word>>i&1:
            a,b=row[m]
            c,d=row[j]
            options=[a,b]+([0] if a<=0<=b else [])
            others=[c,d]+([0] if c<=0<=d else [])
            coeff=min(options,key=lambda w:max(w*l,w*h))
            rival=max(others,key=lambda w:min(w*l,w*h))
            modified.append((i,coeff,rival))
        else:coeff,rival=u[m],u[j]
        left=fp.rn(left+fp.rn(max(l*coeff,h*coeff),I))
        right=fp.rn(right+fp.rn(min(l*rival,h*rival),I))
    require(left<=right,"a modification is not a counterexample")
    return modified


def verify(lib,w,h,raw,*,scalar=False,check_examples=False):
    t0=perf_counter()
    require(type(h) is int and 0<=h<=65536,"unsupported displacement")
    head,matrix=deserialize(raw)
    require(head["weights"]==signature(w) and type(head["h"]) is int and head["h"]==h,"wrong weight identity")
    model,ranges=reconstruct(lib,w,h,scalar=scalar)
    t=model.t
    require(len(matrix)==len(head["labels"])==t.v,"missing queries")
    t1=perf_counter()
    counts=Counter()
    hist=[0]*(t.d+2)
    critical=[]
    records=[]
    numbers=[]
    geometry=state_s=0
    for q,(rows,labels) in enumerate(zip(matrix,head["labels"],strict=True)):
        start=perf_counter()
        z=f.sc.enclosure(lib,t,q)
        mass,negative,remaining,blocks=map(int,f.replay_one(model,q,z,rows))
        geometry+=perf_counter()-start
        counts.update(domain=mass,definite_fail=negative,band=remaining,safe_all=mass-negative-remaining)
        hist[0]+=negative
        hist[-1]+=mass-negative-remaining
        require(type(labels) is list and len(labels)==blocks,"obligation count")
        binary=[]
        ns=[0]*(t.d+1)
        start=perf_counter()
        for row,item in zip(rows[rows[:,3]>0].tolist(),labels,strict=True):
            require(type(item) is list and len(item)==2 and type(item[0]) is int and 0<=item[0]<=t.d+1,
                    "wrong cost")
            price,how=item
            axes=box.axes(row,t.k,q)
            size=prod(map(len,axes))
            m=max(map(max,axes))
            require(max(map(min,axes))==m and axes[-1]==[q],"target mismatch")
            Y=activation(model,axes)
            for j in box.bits(row[3]):
                require(safe_before(terms(Y,w["U"],ranges,m,j),price-1),"not certified up to price")
            if price<=t.d:
                require(type(how) is list and len(how)==2 and all(type(x) is int for x in how) and
                        0<=how[0]<t.v and row[3]>>how[0]&1 and
                        0<=how[1]<1<<t.d and how[1].bit_count()==price,"invalid intervention")
                changed=witness(Y,w["U"],ranges,m,*how)
                if price>0:
                    critical.append(dict(fee=price,axes=axes,rival=how[0],mask=how[1],rows=changed))
                    if check_examples:
                        alt={**w,"U":[col[:] for col in w["U"]]}
                        for i,m0,j0 in changed:
                            alt["U"][i][m]=m0;alt["U"][i][how[0]]=j0
                        for x in product(*axes):
                            scores=fp.forward(alt,x)
                            require(scores[m]<=scores[how[0]],"actual changed graph")
                            counts["witness_checks"]+=1
            else:require(how is None,"surplus witness")
            hist[price]+=size
            binary.append(int(price==0))
            counts["terminal_groups"]+=1
            counts["terminal_singletons"]+=int(size==1)
        state_s+=perf_counter()-start
        records.append((rows,np.asarray(binary,np.int16)))
    require(sum(hist)==counts["domain"]==t.v**t.k and all(type(head["counts"].get(k)) is int and
           head["counts"][k]==counts[k] for k in ("domain","safe_all","definite_fail","band")),"census")
    out=packet.materialize(model,records,dict(inputs=t.v**t.k,refuted=hist[0],ties=0))
    result=dict(hist=hist,counts=dict(counts),witnesses=critical,id_sha256=sha256(out).hexdigest(),
                setup_s=t1-t0,geometry_s=geometry,dp_s=state_s,total_s=perf_counter()-t0)
    return result,out
