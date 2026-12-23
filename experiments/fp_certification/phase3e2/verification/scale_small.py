"""Direct maxima, integer graph, and all-path minima. No timing conclusions."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product,combinations
from hashlib import sha256
from time import perf_counter
import argparse
import math
import numpy as np
from ..scale import engine as e
from ..scale.budget import weights,run_items,chains
from ..pipeline import ROOT,wire,write
from ...phase3c.small import synthetic
from ...phase3c.checker import require
from ...phase3c import arithmetic as fp
from ...phase3d.coeff import coefficients

Q=e.Q
ONE=fp.ONE
UNITS=1<<384


@lru_cache(16384)
def aexp(g):
    if g==0:return UNITS,UNITS
    if g>=150*ONE:return 0,1<<(384-150)
    return fp._exp_bounds(g,384,64)


def scaled_reference(g,lo,hi):
    require(0<=lo<=hi<=Q and g>=0,"weight range")
    if not g:
        require(lo==hi==Q,"peak")
        return
    if g>=64*ONE:
        require(lo==0 and hi>=1,"small exponential")
        return
    a,b=aexp(g)
    # Exact u*g (not the rounded-up value used by C++).
    d=24
    u=1<<d
    eta=1<<(384-150)
    require(lo==0 or (lo*UNITS+Q*eta)*u*(ONE*u)<=Q*a*(u-1)*(ONE*u-g),"exponential low")
    require(hi==Q or (hi*UNITS-Q*eta)*u*(ONE*u-g)>=Q*b*(u+1)*(ONE*u),"exponential high")


def audit_weights(lib,t,w):
    data=coefficients(w,44)
    for name,array in zip(("a","b","C","E"),t.parts[:4],strict=True):
        require(np.array_equal(array,data[name]),"projection mismatch "+name)
    number=0
    for q in range(t.v):
        z=e.enclosure(lib,t,q)
        for m in range(q,t.v):
            s=data["scores"][q]
            c=max([s[-1][q]]+[max(v[:m+1]) for v in s[:-1]])
            for i in range(t.k):
                for token in ([q] if i==t.k-1 else range(m+1)):
                    l,h=map(int,z[m,i,token])
                    scaled_reference(c-s[i][token],l,h)
                    number+=1
    return data,number


def local(data,h,q,m,i,token,k):
    exponent=k-1 if i<2 else k-i
    u=1<<24
    floor=Q*(u-1)**exponent//u**exponent
    ceil=-((-Q*(u+1)**exponent)//u**exponent)
    def low(x,a,b):return min(a*x,b*x)//Q
    l,r=map(int,h[m,i,token])
    out=[]
    for j in range(len(data["a"])):
        a,c=int(data["a"][q,m,j]),int(data["C"][q,m,j])
        b,f=int(data["b"][m,i,token,j]),int(data["E"][m,i,token,j])
        out.append([low(low(a-c,floor,ceil)+b-f,l,r),low(low(a,floor,ceil)+b,l,r),
                    low(low(-c,floor,ceil)-f,l,r)])
    return np.asarray(out,np.int64)


def audit_model(lib,cfg):
    w,raw=synthetic(*cfg)
    v,k,d,_=cfg
    t=e.prepare(lib,w)
    data,number=audit_weights(lib,t,w)
    census=Counter(weights=number)
    for q in range(v):
        h=e.enclosure(lib,t,q)
        coarse=e.coarse(lib,t,h,q)
        decisions=[]
        for policy in range(2):
            order,row=e.run_row(lib,t,h,q,policy)
            _,check=e.run_row(lib,t,h,q,policy,order)
            require(np.array_equal(row,check),"different verification")
            require(np.array_equal(coarse,row[:,:,0]),"coarse mismatch")
            ranks=[{token:r+1 for r,token in enumerate(a[:m].tolist())} for m,a in enumerate(order)]
            decisions.append((ranks,row))
        counts=Counter()
        minimum={}
        s=data["scores"][q]
        cache={}
        actual={}
        def add(tag,a):
            counts[tag]+=1
            if tag in minimum:np.minimum(minimum[tag],a,out=minimum[tag])
            else:minimum[tag]=a.copy()
        for prefix in product(range(v),repeat=k-1):
            x=prefix+(q,)
            m=max(x)
            n=sum(t0!=m for t0 in prefix)
            if m not in cache:
                c=max([s[-1][q]]+[max(v0[:m+1]) for v0 in s[:-1]])
                vals={(i,t0):local(data,h,q,m,i,t0,k) for i in range(k)
                      for t0 in ([q] if i==k-1 else range(m+1))}
                cache[m]=c,vals
            c,vals=cache[m]
            M=max(s[i][t0] for i,t0 in enumerate(x))
            for i,t0 in enumerate(x):
                key=m,M,i,t0
                if key in actual:continue
                l,r=map(int,h[m,i,t0])
                a,b=aexp(c-M)
                weight=fp.exp_neg(fp.rn(s[i][t0]-M))
                require(l*ONE*UNITS<=a*weight*Q and b*weight*Q<=r*ONE*UNITS,
                        "actual scaled weight excluded")
                actual[key]=True
            A=sum(vals[i,t0] for i,t0 in enumerate(x))
            result=fp.forward(w,x)
            gap=result[m]-max(b for j,b in enumerate(result) if j!=m)
            census["inputs"]+=1
            census["strict"]+=int(gap>0)
            census["ties"]+=int(gap==0)
            for policy,(rank,table) in enumerate(decisions):
                r=max((rank[m][t0] for t0 in prefix if t0!=m),default=0)
                add((policy,m,n,r),A)
                if r:add((policy,m,n,0),A)
                flag=int(table[m,n,r,0])>=16
                require(not flag or gap>0,"false certificate")
                census[f"covered{policy}"]+=int(flag)
                census[f"coarse{policy}"]+=int(table[m,n,0,0]>=16)
                census[f"separate{policy}"]+=int(table[m,n,r,1]>=16)
        census["realized_weights"]+=len(actual)
        for (policy,m,n,r),A in minimum.items():
            expect=math.comb(k-1,n)*(m**n if r==0 else (r**n-(r-1)**n))
            require(expect==counts[policy,m,n,r],"incomplete group")
            v4=A[:,0].copy()
            v3=A[:,1]+A[:,2]
            g=A[:,1].copy()
            v4[m]=v3[m]=g[m]=e.BIG
            needed=[int(u.min()) for u in (v4,v3,g)]+[int(v4.argmin()),int(v3.argmin())]
            require(needed==decisions[policy][1][m,n,r].tolist(),"wrong extremum")
            census["tested_tuples"]+=1
        for policy,(_,row) in enumerate(decisions):
            require(np.count_nonzero(row[...,0]!=e.BIG)==sum(1 for a in minimum if a[0]==policy),
                    "extra group")
    require(census["inputs"]==v**k,"domain census")
    require(census["coarse0"]==census["coarse1"],"coarse order dependence")
    return dict(model=cfg,weights_sha256=sha256(raw).hexdigest(),audit=dict(census))


def interval_checks(lib):
    number=0
    rng=np.random.Generator(np.random.PCG64(2026122208))
    for p in range(5,59):
        gaps={0,1,2,(1<<63)-1}
        for r in (1,2,5,16,32,319,1024,1536,2000,2047,2048):
            for t0 in (-1,0,1):
                x=(r<<(p-5))+t0
                if 0<=x<1<<64:gaps.add(x)
        extra=rng.integers(0,min(1<<63,70<<p),256,dtype=np.uint64)
        a=np.asarray(sorted(gaps)+extra.tolist(),np.uint64)
        z=np.empty((len(a),2),np.int64)
        require(lib.weight_batch(p,lib.grid,a,len(a),z)==0,"exponential range")
        for x,(l,r) in zip(a.tolist(),z.tolist(),strict=True):
            scaled_reference(x<<(149-p),l,r)
        number+=len(a)
    return number


def budget_checks():
    totals=Counter()
    for length in range(1,10):
        scores=[(i+2)**3*(i%3+1) for i in range(length)]
        for bits in product(range(2),repeat=length):
            actual=[0]*length
            for count in range(length):
                for cuts in combinations(range(1,length),count):
                    borders=[0,*cuts,length]
                    mass=sum(sum(scores[a:b]) for a,b in zip(borders,borders[1:]) if all(bits[a:b]))
                    actual[count]=max(actual[count],mass)
                    totals["joint_choices"]+=1
            runs=list(run_items(bits,scores))
            free=sum(u for p,u,r in runs if not p)
            v,ev,od=chains([u for p,u,r in runs if p==1],[u for p,u,r in runs if p==2])
            for b,x in enumerate(actual):
                i=min(b,len(v)-1)
                require(v[i]+free==x and v[i]<=ev[i]+od[i] and max(ev[i],od[i])<=v[i],
                        "parity chain")
                totals["budget_points"]+=1
    for n in range(6):
        for m in range(6):
            for it in range(12):
                a=[(i*7+it)%9 for i in range(n)]
                z=[(i*3+it*9)%29 for i in range(m)]
                costs=[1]*n+[2]*m
                values=a+z
                dp=[0]*(sum(costs)+1)
                for w,x in zip(costs,values,strict=True):
                    for j in range(len(dp)-1,w-1,-1):dp[j]=max(dp[j],dp[j-w]+x)
                require(dp==chains(a,z)[0],"knapsack disagrees")
                totals["forests"]+=1
    return dict(totals)


def batch(configs):
    with e.build() as lib:return [audit_model(lib,cfg) for cfg in configs]


def run(full,workers):
    t=perf_counter()
    configs=list(product((3,5,8),(2,3,4,5),(1,4),range(10 if full else 1)))
    if not full:configs=[cfg for cfg in configs if cfg[0]**cfg[1]<=4096]
    configs.sort(key=lambda c:-(c[0]**c[1]*c[2]))
    with e.build() as lib:
        boundary=interval_checks(lib)
        negative=0
        w=synthetic(5,4,4,0)[0]
        tab=e.prepare(lib,w)
        h=e.enclosure(lib,tab,0)
        order,res=e.run_row(lib,tab,h,0,0)
        for key,value in [((2,0),1),((1,0),-1),((4,0),100),((1,4),5),((3,1),0)]:
            changed=order.copy()
            changed[key]=value
            try:e.run_row(lib,tab,h,0,0,changed)
            except ValueError:negative+=1
        require(negative==5,"accepted bad permutation")
        metadata=lib.meta
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=sorted([item for part in pool.map(batch,[configs[i::workers] for i in range(workers)])
                    for item in part],key=lambda item:item["model"])
    total=Counter()
    for row in data:total.update(row["audit"])
    return dict(time=perf_counter()-t,n=len(data),intervals=boundary,invalid=negative,
                budget=budget_checks(),build=metadata,counts=dict(total),data=data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    output=run(a.full,a.workers)
    print(output["counts"],output["budget"],output["intervals"],output["time"])
    if a.save:write(ROOT/"results"/("scale_small.json" if a.full else "scale_smoke.json"),wire(output))
