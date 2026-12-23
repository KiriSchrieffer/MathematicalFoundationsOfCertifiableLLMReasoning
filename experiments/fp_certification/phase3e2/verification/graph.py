"""Exhaustive small graph and hypergraph checks for ORDER and CHAIN.

The model family is independent of the trained archives. Graphs specify
regularity tests, not a way to select an order from empirical truth.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,permutations,product
from math import comb
from time import perf_counter
from pathlib import Path
from functools import lru_cache
from random import Random
import argparse
import numpy as np
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require,validate
from ..scale import engine as e
from ..pipeline import signature,wire,write,ROOT


@lru_cache(None)
def substitute(R,a):
    L=128*R
    term=Fraction(1)
    s=term
    for j in range(1,(256*L).bit_length()):
        term*=Fraction(a,j*R)
        s+=term
    return (4*L*s//1)*fp.ONE//8


def make(m,E,scaled=False):
    R=1<<m.bit_length()
    d=1<<((m+3).bit_length()+((m+3).bit_length()&1))
    L=128*R
    require(d>=m+4 and R>=m+1 and d<=256 and m<=127,"shape")
    v=m+1
    ONE=fp.ONE
    def unit(i):return [ONE*int(i==j) for j in range(d)]
    rows=[unit(j) for j in range(d)]
    w={k:[[0]*d for _ in range(d)] for k in "QK"}
    w["E"]=rows[:v]
    w["P"]=rows[v:v+3]
    w["V"]=w["O"]=rows
    w["Q"][m][0]=ONE<<(d.bit_length()//2)
    for t in range(m):w["K"][t][0]=t*(ONE//R)
    u=[[0]*v for _ in range(d)]
    for s in range(m):
        u[v][s]=L*ONE
        for t in range(m):
            if s==t:u[t][s]=(-L//2+(1 if (s,s) in E else -1))*ONE
            elif t<s and (s,t) in E:u[t][s]=6*ONE-substitute(R,s-t)
            else:u[t][s]=-2*L*ONE
    w["U"]=[[x//(4*L) for x in row] for row in u] if scaled else u
    require(validate(w)==(3,v,d),"model rejection")
    return w,L


def all_edges(m):
    return [(i,j) for i in range(m) for j in range(i+1)]


def test_model(lib,m,index):
    edge_list=all_edges(m)
    E={edge_list[i] for i in range(len(edge_list)) if index>>i&1}
    w,L=make(m,E)
    u,_=make(m,E,True)
    v=m+1
    t=e.prepare(lib,u)
    h=e.enclosure(lib,t,m)
    from .scale_small import local
    data=dict(zip(("a","b","C","E"),t.parts[:4],strict=True))
    terms={(i,a):local(data,h,m,m,i,a,3) for i in range(3) for a in range(v)}
    calls=verified=flipped=0
    smallest=None
    for a,b in product(range(m),repeat=2):
        x=(a,b,m)
        negative=(a,b) in E
        expected=(a if negative else None)
        a_cost=terms[0,a]+terms[1,b]+terms[2,m]
        passing=True
        for s in range(m):
            if a_cost[s,0]<16:passing=False
            require(a_cost[s,0]<16 or s!=expected,"negative accepted by S1")
        verified+=int(passing)
        if m>10 and not (a==b or (a+b)%m==1 or (a==m-1 and b<3)):continue
        y=fp.forward(w,x)
        z=fp.forward(u,x)
        require(all(y[j]==(4*L)*z[j] for j in range(v)),"dyadic scaling")
        for s in range(m):
            delta=y[m]-y[s]
            require(bool(delta<0)==(s==expected) and delta!=0,"graph inclusion")
            gap=abs(delta)
            require(gap*448>65*fp.ONE,"minimum margin")
            smallest=gap if smallest is None else min(gap,smallest)
        require((not passing) or y[m]>max(y[:-1]),"false accepted point")
        calls+=1
        flipped+=int(negative)
    return dict(m=m,mask=index,domain=m*m,payload=signature(w),direct=calls,negative=flipped,
                support=m*m-len(E),scaled_f4=verified,minimum=smallest)


def run_batch(jobs):
    with e.build() as lib:
        return [test_model(lib,*job) for job in jobs]


def synthesize(m,n,edges):
    A=[i for i in range(m) if 1<<i not in edges]
    B=[i for i in range(m) if 1<<i in edges]
    D={a:{b for b in B if ((1<<a)|(1<<b)) not in edges} for a in A}
    A.sort(key=lambda a:(len(D[a]),a))
    w=[r**n-(r-1)**n for r in range(1,m+1)]
    upper=sum(w[i+len(D[a])] for i,a in enumerate(A))
    chain=all(D[x]<=D[y] for x,y in zip(A,A[1:]))
    position={b:max([i+1 for i,a in enumerate(A) if b not in D[a]] or [0]) for b in B}
    seq=[]
    for i in range(len(A)+1):
        seq.extend(b for b in B if position[b]==i)
        if i<len(A):seq.append(A[i])
    return upper,chain,seq


def value_fast(m,n,E,seq):
    weight=0
    prefix=0
    for i,x in enumerate(seq,1):
        prefix|=1<<x
        if not any(h>>x&1 and not h&~prefix for h in E):
            weight+=i**n-(i-1)**n
    return weight


def tiny_orders(m,n):
    edges=[h for h in range(1,1<<m) if h.bit_count()<=n]
    orders=[]
    # Test by marking the latest position of every forbidden support.
    for perm in permutations(range(m)):
        bits=[1<<max(i for i,t in enumerate(perm) if h>>t&1) for h in edges]
        orders.append(bits)
    score=[sum((j+1)**n-j**n for j in range(m) if not (mask>>j&1)) for mask in range(1<<m)]
    optimum=np.zeros(1<<len(edges),np.int64)
    lut=np.asarray(score,np.int64)
    for row in orders:
        failures=np.zeros(len(optimum),np.int64)
        for i,v in enumerate(row):
            size=1<<i
            failures[size:2*size]=failures[:size]|v
        np.maximum(optimum,lut[failures],out=optimum)
    matches=nonchain=hidden=certified=0
    for mask,actual in enumerate(optimum.tolist()):
        E={h for i,h in enumerate(edges) if mask>>i&1}
        upper,chain,seq=synthesize(m,n,E)
        val=value_fast(m,n,E,seq)
        require(val<=actual<=upper and (actual==upper)==(chain and val==upper),"degree bound")
        nonchain+=int(not chain)
        hidden+=int(chain and val<upper)
        matches+=int(actual==val)
        certified+=int(actual==upper)
    return dict(m=m,n=n,masks=len(optimum),permutations=len(orders),tight=certified,
                nonchain=nonchain,joint_only_obstacle=hidden,order_optimal=matches)


def run(workers):
    start=perf_counter()
    small=[tiny_orders(m,n) for m,n in [(1,2),(2,2),(3,2),(4,2),(5,2),(3,3),(4,3),(4,4)]]
    jobs=[(m,mask) for m in range(1,5) for mask in range(1<<(m*(m+1)//2))]
    rng=Random(2026122209)
    for m in [5,6,8,10,12,24,40]:
        length=m*(m+1)//2
        for value in [0,(1<<length)-1,rng.getrandbits(length)]:
            jobs.append((m,value))
    jobs.sort(key=lambda x:-x[0])
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results=sorted([x for z in executor.map(run_batch,[jobs[i::workers] for i in range(workers)]) for x in z],
                       key=lambda r:(r["m"],r["mask"]))
    totals={k:sum(r[k] for r in results) for k in ("domain","direct","negative","support","scaled_f4")}
    totals["min_units"]=min(r["minimum"] for r in results)
    return dict(models=len(results),seconds=perf_counter()-start,orders=small,totals=totals,
                source=sha256(Path(__file__).read_bytes()).hexdigest(),results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    result=run(args.workers)
    if args.save:write(ROOT/"results/order_checks.json",wire(result))
    print(result["orders"],result["models"],result["totals"])
