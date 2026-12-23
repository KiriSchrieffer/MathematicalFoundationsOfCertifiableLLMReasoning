"""Synthetic full-domain audit of the local interval proof and the widened S1 table.

No saved model, reference-census or experimental-output file is read. The final
small-domain oracle uses the scalar 3A arithmetic and EVERY support mask.
"""
from . import oracle
from .oracle import I,U,need,ref,hashes,receipt,HERE
from .. import rows,check,cover
from ...fast import engine
from ...numerics import terminal
from ....phase3c import small,arithmetic
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from argparse import ArgumentParser
import os
import tempfile
import numpy as np

Q=1<<44


def inner(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def lo(f):
    return (Q*f.numerator)//f.denominator


def hi(f):
    return -lo(-f)


def reference(w):
    k,v,d=(len(w[x]) for x in ("P","E","O"))
    base=[[ref.add(e,p) for e in w["E"]] for p in w["P"]]
    r=base[-1]
    vals=[[ref.linear(e,w["V"]) for e in layer] for layer in base]
    scores=[]
    root=ref.sqrt_int(d)
    for row in r:
        q=ref.linear(row,w["Q"])
        scores.append([[ref.rn(ref.dot(q,ref.linear(x,w["K"]))*I,root) for x in options]
                       for options in base])
    return r,scores,vals


def coefficients(w,front,radius):
    """Direct physical rational version of the column-wise legacy formula."""
    k,v,d=(len(w[x]) for x in ("P","E","O"))
    r,_,vals=front
    u=F(1,1<<24)
    t=F(1,1<<150)
    A=1+u
    gd=A**d-1
    kap=A**(2+k+d)-1
    tau=d*t*A**(d-1)
    maxsum=[sum(max(abs(z[a]) for z in opts) for opts in vals) for a in range(d)]
    bz=[A**k*t*m/I+k*t*A**(k-1) for m in maxsum]
    cols=list(zip(*w["O"]))
    bo=[A*(A**d*inner(bz,map(abs,col))/I+tau) for col in cols]
    all_options=[[oracle.neighbors(x,radius) for x in col] for col in zip(*w["U"])]
    def project(direction,row,dim,loss):
        ranges=all_options[direction]
        extreme=[max(map(abs,c)) for c in ranges]
        lower=sum(min(x*t for t in c) for x,c in zip(row,ranges))
        upper=sum(max(x*t for t in c) for x,c in zip(row,ranges))
        return lo(F(lower,I**dim)),lo(F(-upper,I**dim)),hi(loss(extreme))
    c0=[]
    for q in range(v):
        def penalty(U):
            return (u+A*gd)*inner(map(abs,r[q]),U)/I**2+(1+gd)*inner(bo,U)/I+tau
        c0.append([project(j,r[q],2,penalty) for j in range(v)])
    c1=[]
    for layer in vals:
        choices=[]
        for x in layer:
            vec=[inner(x,col) for col in cols]
            magn=[inner(map(abs,x),map(abs,col)) for col in cols]
            def error(U):
                return (kap+gd*(1+kap))*inner(magn,U)/I**3
            choices.append([project(j,vec,3,error) for j in range(v)])
        c1.append(choices)
    return np.array(c0,np.int64),np.array(c1,np.int64)


def directional_cost(components,w,q,x,m,j,scaled):
    """Compute a weighted 44-bit lower bound for fixed (x,m,j), either order."""
    a,b=components
    def lower(row):
        return int(row[m][0])+int(row[j][1])-int(row[m][2])-int(row[j][2])
    alpha=lower(a[q])
    total=0
    for i,t in enumerate(x):
        n=len(x)-max(1,i)
        eta=F(1,1<<24)
        endpoints=(lo((1-eta)**n),hi((1+eta)**n))
        raw=min(alpha*u for u in endpoints)//Q+lower(b[i][t])
        left,right=scaled[max(x),i,t]
        total+=min(raw*int(left),raw*int(right))//Q
    return total


@lru_cache(maxsize=8192)
def exponent(mag):
    return ref.exp_negative(-mag)


@lru_cache(maxsize=8192)
def real_scale(gap):
    if not gap:
        return F(1),F(1)
    return ref.exp_bounds(F(-gap,I),40,180)


def activated(w,front,x):
    r,s,v=front
    m,q=max(x),x[-1]
    scores=[s[q][i][t] for i,t in enumerate(x)]
    M=max(scores)
    c=max([max(row[:m+1]) for row in s[q][:-1]]+[s[q][-1][q]])
    h=[exponent(ref.rn(M-value)) for value in scores]
    den=ref.total(h)
    p=[ref.rn(a*I,den) for a in h]
    z=ref.linear(p,[v[i][t] for i,t in enumerate(x)])
    Y=ref.add(r[q],ref.linear(z,w["O"]))
    return Y,h,den,real_scale(c-M)


def true_curve(w,y,radius,m):
    """The same paid mask is used for both columns, even on zero terms."""
    d=len(y)
    cols=list(zip(*w["U"]))
    bounds=[]
    for col in cols:
        data=[]
        for t,x in zip(y,col):
            opts=oracle.neighbors(x,radius)
            data.append([(ref.rn(t*x,I),ref.rn(t*x,I)),
                         (ref.rn(min(t*z for z in opts),I),ref.rn(max(t*z for z in opts),I))])
        bounds.append(data)
    def eval_mask(mask):
        out=[(ref.total([terms[(mask>>i)&1][0] for i,terms in enumerate(data)]),
              ref.total([terms[(mask>>i)&1][1] for i,terms in enumerate(data)])) for data in bounds]
        return out
    full=eval_mask((1<<d)-1)
    minimum=d+1
    for mask in range(1<<d):
        out=eval_mask(mask)
        if any(j!=m and out[m][0]<=z[1] for j,z in enumerate(out)):
            minimum=min(minimum,mask.bit_count())
    return minimum,full


def unroll(k,q,row):
    key,left,right,pending=row
    ident,z=divmod(key&0xffffffff,64**2)
    m,first=divmod(ident,5)
    ids=[i for i in range(k-1) if k==3 or i!=first][-2:]
    untouched=[i for i in range(k-1) if i not in ids]
    x=[[] for _ in range(k-1)]+[[q]]
    for i,t in zip(untouched,(z//64,z%64)):
        x[i]=[t]
    for i,word in zip(ids,(left,right),strict=True):
        x[i]=[t for t in range(64) if word>>t&1]
    need(all(x) and max(map(max,x))==max(map(min,x))==m,"terminal geometry")
    return x


def fixed_mask_test(base,w,front,model,Y,h,stats):
    # Hand-made variable maxima, with the target fixed by q.
    options=[list(range(len(w["E"]))) for _ in w["P"][:-1]]+[[len(w["E"])-1]]
    a=check.activation(model,options)
    b=terminal._box(w,front,options)
    need(a==b,"activation mismatch")
    q=options[-1][0]
    selected=front[1][q]
    maxlo=max(min(row[t] for t in axis) for row,axis in zip(selected,options))
    maxhi=max(max(row[t] for t in axis) for row,axis in zip(selected,options))
    stats["changing_peak_boxes"]+=int(maxlo<maxhi)
    for x in product(*options):
        need(all(l<=v<=r for v,(l,r) in zip(Y[x][0],a)),"missing activation")
        stats["changing_box_visits"]+=1


def test(model_name,w,lib,stats):
    k,v,d=(len(w[a]) for a in ("P","E","O"))
    front=reference(w)
    base=engine.prepare(lib,w)
    need(front==base.front,"hardware front")
    all_inputs=list(product(range(v),repeat=k))
    activations={x:activated(w,front,x) for x in all_inputs}
    stats["models"]+=1
    stats["different_inputs"]+=len(all_inputs)
    previous=None
    profiles=[]
    for h in (0,1,8):
        stats["certificates"]+=1
        head,stored,labels=cover.generate(lib,w,h)
        blob=cover.serialize(head,stored,labels)
        result,ids=check.verify(lib,w,h,blob,scalar=True,check_examples=True)
        nominal,env=cover.wider(base,h)
        check_model,intervals=check.reconstruct(lib,w,h,scalar=True)
        raw=cover.projection(w,nominal,env)
        independent=coefficients(w,front,h)
        for original,exact in zip(raw,independent):
            need(np.array_equal(original,exact),"rational outward projection")
            stats["projection_scalars"]+=exact.size
        for t in (0,1):
            need(np.array_equal(nominal.t.parts[t]-nominal.t.parts[t+2],check_model.t.parts[t]),"signed projection")
        fixed_mask_test(base,w,front,nominal,activations,h,stats)
        prices={}
        for q,(rows_here,proof) in enumerate(zip(stored,labels,strict=True)):
            n=0
            for row in rows_here.tolist():
                axes=unroll(k,q,row)
                if row[3]:
                    val,why=proof[n]
                    n+=1
                    a=check.activation(nominal,axes)
                    b=terminal._box(w,front,axes)
                    need(a==b,"activation box mismatch")
                    stats["variable_groups"]+=int(any(len(t)>1 for t in axes))
                    stats["boundary_groups"]+=1
                else:
                    val=0
                for x in product(*axes):
                    need(x not in prices,"overlap")
                    prices[x]=val
            need(n==len(proof),"spurious local result")
        exact_hist=Counter()
        failures=[]
        actual=[]
        weights=[engine.sc.enclosure(lib,nominal.t,q) for q in range(v)]
        for x in all_inputs:
            m,q=max(x),x[-1]
            y,hh,D,scale=activations[x]
            z=weights[q]
            for i,(token,ex) in enumerate(zip(x,hh)):
                l,r=z[m,i,token]
                need(F(int(l),Q)<=scale[0]*ex/I<=scale[1]*ex/I<=F(int(r),Q),"S1 exponential enclosure")
                stats["weight_checks"]+=1
            true,full=true_curve(w,y,h,m)
            actual.append(true)
            observed=prices.get(x,d+1)
            need(observed==true,"wrong threshold on actual input")
            exact_hist[true]+=1
            stats["mask_visits"]+=1<<d
            stats["critical"]+=int(0<true<=d)
            if not true:
                failures.append(sum(t*v**(k-1-i) for i,t in enumerate(x)))
            for j in range(v):
                if j==m:
                    continue
                for a,b in ((m,j),(j,m)):
                    projected=directional_cost(raw,w,q,x,a,b,z)
                    min_gap=full[a][0]-full[b][1]
                    lower=min(t*F(D*min_gap,I**2) for t in scale)
                    need(F(projected,Q)<=lower,"expanded directional guarantee")
                    stats["signed_edges"]+=1
        need(ids.tolist()==failures,"nominal failure IDs")
        need([exact_hist[j] for j in range(d+2)]==result["hist"],"histogram")
        if previous is not None:
            need(all(y<=x for x,y in zip(previous,actual)),"rank-radius monotonicity")
        previous=actual
        profiles.append(dict(radius=h,hist=result["hist"],safe=head["counts"]["safe_all"],
                             band=head["counts"]["band"],strict_bad=head["counts"]["definite_fail"]))
    return dict(name=model_name,shape=[k,v,d],results=profiles)


def cases():
    for i,shape in enumerate(((2,3,2),(3,3,3),(4,3,4),(3,4,2),(3,5,3),(4,4,4))):
        for rep in (1,3):
            w=small.synthetic(*shape,rep)[0]
            if rep==3:
                for u in w["U"]:
                    u[1]=u[0]
            yield f"synthetic-{i}-{rep}",w
    for sign in (0,1,-1):
        d=2 if sign==0 else 3
        zero=[[0]*d for _ in range(d)]
        w=dict(E=[[I]*d for _ in range(2)],P=[[0]*d for _ in range(3)],
               Q=zero,K=zero,V=zero,O=zero,U=[[0,I+3*U],[I+U,0]]+([[sign*U//2]*2] if sign else []))
        yield f"parity-{sign}",w
    z=[[0]*2 for i in range(2)]
    yield "signed-zero",dict(E=[[-I,0],[I,0]],P=[[0]*2 for _ in range(3)],
                              Q=z,K=z,V=z,O=z,U=[[0,0],[0,0]])


def main():
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    paths=[Path(__file__),*(Path(m.__file__) for m in (oracle,ref,arithmetic,small,rows,check,cover,engine,terminal)),
           *[HERE.parents[1]/"fast"/k for k in ("columns.cpp","columns.py","propose.cpp","interval.cpp","gate.hpp","ids.cpp")],
           *[HERE.parents[1]/"verification"/k for k in ("sparse.cpp","scale.cpp","gate.hpp")],
           HERE.parents[1]/"scale"/"scale.cpp",HERE.parents[1]/"native.cpp"]
    src=hashes(paths)
    stats=Counter()
    tempfile.tempdir=str(HERE)
    for var in ("TEMP","TMP","TMPDIR"):
        os.environ[var]=str(HERE)
    with engine.build(cached=True,columns=True,gate=True,parallel=False) as lib:
        programs=[test(name,w,lib,stats) for name,w in cases()]
    need(hashes(paths)==src,"source changed")
    receipt("pipeline.json",dict(files=src,counts=stats,synthetic=programs),args.write)
    print(stats)


if __name__=="__main__":
    main()
