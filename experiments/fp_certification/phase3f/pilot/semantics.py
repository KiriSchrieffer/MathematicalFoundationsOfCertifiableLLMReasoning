"""Check reversed S1 masks against scalar signed costs, and construct a common FP32 family."""
from collections import defaultdict,Counter
from itertools import product
from math import isqrt
from fractions import Fraction
from hashlib import sha256
from .base import sc,choice,wire,build,need,neg,pack,OUT,archive
from .planning import analyse,read_masks
from ...phase3e2.verification.scale_small import audit_weights
from ...phase3c.small import synthetic
from ...phase3c import arithmetic as fp
from ... import preflight as second
import sys,psutil
import numpy as np

I=fp.ONE
Q=1<<44


def family(m,s):
    """All losses are (i,s+i,m) for i<s; final label is always m on this root."""
    need(1<=s and 2*s<=m and m<=62,"shape")
    v=m+1
    d=4
    while d<m+2:d*=4
    blank=lambda r,c:[[0]*c for _ in range(r)]
    w={c:blank(d,d) for c in "QKVO"}
    w.update(E=blank(v,d),P=blank(3,d),U=blank(d,v))
    for a in range(v):w["E"][a][a]=I
    w["P"][0][m+1]=I
    w["Q"][m][0]=isqrt(d)*I
    for a in range(s):w["K"][a][0]=I
    for a in range(d):w["O"][a][a]=w["V"][a][a]=I
    for j in range(m):
        w["U"][m+1][j]=3*I
        for a in range(m):
            w["U"][a][j]=(-2 if j<s and a in (j,s+j) else -6)*I
    return w


def cost(raw,H,q,m,j,i,t,back):
    y,o=(j,m) if back else (m,j)
    order=len(raw["scores"][q])
    p=order-max(1,i)
    left=Q*((1<<24)-1)**p//(1<<(24*p))
    right=-(-Q*((1<<24)+1)**p//(1<<(24*p)))
    r=int(raw["a"][q,y,o])-int(raw["C"][q,y,o])
    u=min(left*r,right*r)//Q+int(raw["b"][y,i,t,o])-int(raw["E"][y,i,t,o])
    lo,hi=map(int,H[m,i,t])
    return min(u*lo,u*hi)//Q


def verify(w,lib,focus=None):
    t=sc.prepare(lib,w)
    v,k=t.v,t.k
    table,weights=audit_weights(lib,t,w)
    stats=Counter(scaled_factors=weights)
    commit=sha256()
    gap=None
    for q in (range(v) if focus is None else [v-1]):
        H=sc.enclosure(lib,t,q)
        sparse=neg(lib,t,q,H)
        masks,stat=choice.choose(lib,t,q,H)
        choice.verify(lib,t,q,H,masks)
        analyse(q,k,v,masks,sparse,Counter())
        occupied=set()
        failed=defaultdict(set)
        cache={}
        words=product(range(v if focus is None else q),repeat=k-1)
        for pre in words:
            x=pre+(q,)
            m=max(x)
            n=sum(t!=m for t in pre)
            symbols=frozenset(t for t in pre if t!=m)
            y=fp.forward(w,x)
            need(y==second.forward(w,x),"scalar discrepancy")
            margin=y[m]-max(y[j] for j in range(v) if j!=m)
            if gap is None or abs(margin)<gap:gap=abs(margin)
            extremes=[]
            for rev in (False,True):
                totals=[0]*v
                for i,a in enumerate(x):
                    key=m,a,i,rev
                    if key not in cache:
                        cache[key]=[cost(table,H,q,m,j,i,a,rev) if j!=m else 0 for j in range(v)]
                    totals=[l+r for l,r in zip(totals,cache[key],strict=True)]
                for j in range(v):
                    if j!=m and totals[j]>=16:
                        need((y[j]>y[m] if rev else y[m]>y[j]),"invalid signed comparison")
                extremes.append((max if rev else min)(n for j,n in enumerate(totals) if j!=m))
            pos,negative=extremes[0]>=16,extremes[1]>=16
            if negative:
                occupied.add((m,n))
                failed[m,n].add(symbols)
            if focus is not None:
                pair=x[0]<focus and x[1]==focus+x[0]
                need((margin<0)==pair==negative and pos!=pair and margin!=0,"common-support realization")
            stats.update(words=1,strict=int(margin>0),ties=int(margin==0),negative=int(negative),positive=int(pos))
        for m in (range(q,v) if focus is None else [q]):
            upper=(k-int(m>q)) if m else 1
            for n in (range(upper) if focus is None else [2]):
                need(bool(sparse[m,n,v,0])==((m,n) in occupied),"root exclusion")
                if n==0:continue
                bad={a for a in range(m) if frozenset((a,)) in failed[m,n]}
                detail=[(1<<a if a in bad else sum(1<<b for b in bad if frozenset((a,b)) in failed[m,n])) for a in range(m)]
                need(detail==read_masks(sparse,m,n,v),"witness mask discrepancy")
        altered=sparse.copy()
        altered[q,0,v,0]^=np.uint64(1)
        need(lib.negative_row(k,v,q,t.ptrs,H,altered,1)!=0,"changed occupancy accepted")
        altered=sparse.copy()
        altered[v-1,1,0,0]^=np.uint64(1)
        need(lib.negative_row(k,v,q,t.ptrs,H,altered,1)!=0,"changed exclusion accepted")
        stats["rejected"]+=2
        commit.update(pack(sparse))
    return dict(stats=dict(stats),minimum_absolute_margin=str(Fraction(gap,I)),digest=commit.hexdigest())


def run(save):
    psutil.Process().cpu_affinity([4 if 4 in psutil.Process().cpu_affinity() else psutil.Process().cpu_affinity()[0]])
    records=[]
    with build() as lib:
        for k,v,d in [(3,3,4),(4,3,8),(5,3,4),(4,4,4),(3,5,8)]:
            for i in range(5):
                w,_=synthetic(v,k,d,101+i)
                if i==4:
                    for row in w["U"]:row[:]=[row[0]]*v
                records.append(dict(kind="small",k=k,v=v,d=d,rep=i,**verify(w,lib)))
        for m,s in [(2,1),(4,1),(5,1),(4,2),(6,2),(8,2),(9,2),(10,2),(12,3),(13,3),(15,5),(17,4)]:
            records.append(dict(kind="template",m=m,s=s,**verify(family(m,s),lib,s)))
    doc={}
    for kind in ("small","template"):
        c=Counter()
        for row in records:
            if row["kind"]==kind:c.update(row["stats"])
        doc[kind]=dict(c)
    doc["records"]=records
    archive(OUT/"semantics.json",wire(doc),save)
    print(doc["small"],doc["template"])


if __name__=="__main__":run("--save" in sys.argv)
