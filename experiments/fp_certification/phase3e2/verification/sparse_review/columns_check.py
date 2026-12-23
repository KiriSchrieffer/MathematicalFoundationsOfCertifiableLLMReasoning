"""Column relaxations checked using rational equations, independent of the projection code.

These are algebraic fixtures for already computed local vectors. No network
weights or model files are loaded and no learned model is created or run.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product
from random import Random

import numpy as np

from ...fast import columns as col, engine as e
from .geometry import check, Q


I=e.ONE


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def ticks(x):
    return (x*Q).__floor__()


def upper(x):
    return (x*Q).__ceil__()


def divide(v):
    return [F(x,I) for x in v]


def projection(k,v,d,kind):
    rng=Random(1901+19871*k+23*v+d)
    def number():
        # A 24-bit-or-shorter integer multiplied by a fixed binary power.
        exponent=rng.choice((13,21,27)) if kind!="dyadic" else 13
        return rng.randint(-943,943)*(I>>exponent)
    if kind in ("boundary","loss"):
        residual=[[I if kind=="loss" else 128*I,0] for _ in range(v)]
        readout=[[I for _ in range(v)],[0]*v]
        if kind=="loss":
            readout[0][1]+=3*(I>>23)
        output=[[0]*d for _ in range(d)]
        values=[[[0]*d for _ in range(v)] for _ in range(k)]
    else:
        residual=[[number() for _ in range(d)] for _ in range(v)]
        readout=[[number() for _ in range(v)] for _ in range(d)]
        output=[[number() for _ in range(d)] for _ in range(d)]
        values=[[[number() for _ in range(d)] for _ in range(v)] for _ in range(k)]
        if kind=="fallback":
            readout[0][0]=1
        if kind=="identical":
            for row in readout:
                row[1]=row[0]
    # No embedding, key, query or value matrix. This runs a local operator only.
    data=e.Projection(dict(U=readout,O=output),k,v,d,(residual,None,values))
    return data,residual,readout,output,values


def independent(fixture):
    t,residual,readout,output,values=fixture
    k,v,d=t.k,t.v,t.d
    inv=F(1,1<<24)
    eta=F(1,1<<150)
    A=1+inv
    gamma=A**d-1
    kap=A**(k+d+2)-1
    tau=d*eta*A**(d-1)
    h=[sum(max(abs(F(y[j],I)) for y in row) for row in values) for j in range(d)]
    bz=[eta*(a*A**k+k*A**(k-1)) for a in h]
    O=[divide(c) for c in zip(*output,strict=True)]
    U=[divide(c) for c in zip(*readout,strict=True)]
    by=[A*(tau+A**d*dot(bz,list(map(abs,c)))) for c in O]
    local=[]
    for i,layer in enumerate(values):
        for s,row in enumerate(layer):
            x=divide(row)
            y=[dot(x,c) for c in O]
            z=[dot(list(map(abs,x)),list(map(abs,c))) for c in O]
            check(y==[F(a,I*I) for a in t.vo[i][s]],"VO")
            check(z==[F(a,I*I) for a in t.z[i][s]],"absolute VO")
            local.append((i,s,y,[kap*a for a in z],[gamma*(1+kap)*a for a in z],F(0)))
    prior=[]
    for q,z in enumerate(residual):
        r=divide(z)
        prior.append((None,q,r,[inv*abs(a)+b for a,b in zip(r,by,strict=True)],
                      [gamma*(A*abs(a)+b) for a,b in zip(r,by,strict=True)],tau))
    return U,prior+local


def single(z,um,uj):
    first=z[2]
    A,B,bias=z[3:]
    signal=dot(first,um)
    loss=dot([a+b for a,b in zip(A,B,strict=True)],list(map(abs,um)))+bias
    if uj is None:
        return (ticks(signal),ticks(-signal),upper(loss))
    shared=[abs(a)+abs(b) for a,b in zip(um,uj)]
    g=[abs(a-b) for a,b in zip(um,uj)]
    paired=dot(A,g)+dot(B,shared)+2*bias
    excess=dot(A,[x-y for x,y in zip(shared,g,strict=True)])
    return ticks(signal-dot(first,uj)),upper(paired),excess


def check_fixture(lib,k,v,d,kind,counter,paired_lib=None):
    problem=projection(k,v,d,kind)
    f=problem[0]
    cols=col.columns(lib,f)
    slow=col.scalar(f)
    pair=e.sc.vectorized(paired_lib or lib,f)
    check(all(np.array_equal(x,y) for x,y in zip(cols,slow,strict=True)),"column fallback mismatch")
    if pair is None:
        counter["scalar_fallback"]+=1
    else:
        counter["packed"]+=1
    dense=col.expand(cols)
    check(all(np.all((-128*Q<=a)&(a<=128*Q)) for a in dense[:2]),"signal cap")
    check(all(np.all((0<=a)&(a<=Q)) for a in dense[2:]),"radius cap")
    U,observations=independent(problem)
    margins={}
    for obs in observations:
        i,x=obs[:2]
        layer=0 if i is None else 1
        idx=(x,) if i is None else (i,x)
        for m in range(v):
            expected=single(obs,U[m],None)
            check(tuple(map(int,cols[layer][(*idx,m)]))==expected,"column rational value")
            counter["individual_columns"]+=1
        for m,j in permutations(range(v),2):
            address=(x,m,j) if i is None else (m,i,x,j)
            signal,loss,excess=single(obs,U[m],U[j])
            if pair is not None:
                check(int(pair[layer][address])==signal and int(pair[layer+2][address])==loss,
                      "paired rational reference")
            gap=signal-int(dense[layer][address])
            penalty=int(dense[layer+2][address])-loss
            check(gap in (0,1) and penalty>=0,"termwise inclusion")
            delta=gap+penalty
            check(ticks(excess)<=delta<=upper(excess)+2, "integer overhead")
            margins[i,x,m,j]=(signal-loss,signal-loss-delta)
            counter["directions"]+=1
            counter["strict_projection"]+=int(delta>0)
            counter["carry"]+=gap
            counter["min_gap_equalities"]+=int(delta==ticks(excess))
            counter["max_gap_equalities"]+=int(delta==upper(excess)+2)
    rng=Random(654321+d+k+v)
    for q,m,j in product(range(v),repeat=3):
        if m==j or q>m:
            continue
        A,a=margins[None,q,m,j]
        for i,s in product(range(k),range(v)):
            B,b=margins[i,s,m,j]
            d0,d1=sorted((rng.randint(0,2*Q),rng.randint(0,2*Q)))
            w0,w1=sorted((rng.randint(0,Q),rng.randint(0,Q)))
            def edge(alpha,beta):
                y=min(alpha*d0,alpha*d1)//Q+beta
                return min(y*w0,y*w1)//Q
            overhead=edge(A,B)-edge(a,b)
            low=w0*((A-a)*d0//Q+B-b)//Q
            high=-((-w1*(-((-(A-a)*d1)//Q)+B-b))//Q)
            check(0<=low<=overhead<=high<=2*(A-a)+(B-b),"nested enclosure bound")
            counter["nested_edges"]+=1
    if kind=="loss":
        u,w=margins[None,1,1,0]
        z,y=margins[2,1,1,0]
        check(u+z>=16 and w+y<16,"triangle example")
        def weighted(x,v):
            bounds=[]
            for p in (2,2,1):
                low=Q*(U0-1)**p//U0**p
                high=-((-Q*(U0+1)**p)//U0**p)
                bounds.append(min(low*x,high*x)//Q+v)
            return sum(bounds)
        U0=1<<24
        check(weighted(u,z)>=16 and weighted(w,y)<16,"group decision change")
        return dict(pair=u+z,column=w+y,full_pair=weighted(u,z),full_column=weighted(w,y))
    return None


def boundary(lib):
    fixture=projection(3,2,2,"boundary")
    p=fixture[0]
    scalar=col.expand(col.scalar(p))
    check(int(scalar[0].max())==0 and int(scalar[2].max())<=Q,"boundary algebra")
    args=col.pack(p)
    check(args is not None,"expected compact")
    ca=np.empty((2,2,3),np.int64)
    cb=np.empty((3,2,2,3),np.int64)
    code=lib.column_project(*args,ca,cb)
    check(code==0 and all(np.array_equal(x,y) for x,y in zip(col.scalar(p),(ca,cb))),
          "distinct behavior at exactly 128Q")
    return dict(column_code=int(code),scalar_pair_signal=int(scalar[0].max()),
                scalar_pair_loss=int(scalar[2].max()),raw_signal=128*Q)


def run(lib,paired_lib=None):
    counter=Counter()
    example=None
    for k,v,d,kind in [(3,2,2,"loss"),(3,3,3,"dyadic"),(4,6,5,"random"),
                         (4,4,9,"identical"),(5,4,3,"fallback"),(5,3,32,"random"),
                         (5,2,128,"dyadic")]:
        data=check_fixture(lib,k,v,d,kind,counter,paired_lib=paired_lib)
        if data is not None:
            example=data
    return dict(checks=dict(counter),loss=example,boundary=boundary(lib))


if __name__=="__main__":
    with e.build(columns=True,parallel=True) as lib:
        print(run(lib))
