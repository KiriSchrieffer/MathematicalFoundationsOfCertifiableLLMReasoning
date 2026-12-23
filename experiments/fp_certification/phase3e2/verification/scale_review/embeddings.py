"""Independent finite network witnesses for ORDER.md and CHAIN.md.

No model fitting. Integer grid tests use the old scalar 3C implementation.
Larger precisions use a separate rational emulator for these sparse templates.
"""
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
from math import isqrt
import json
from pathlib import Path
from .schedules import require
from .rankgraphs import blockers,simple,exact,weight,conflicts
from ....phase3c import arithmetic as fp


def zeros(n,m):
    return [[0]*m for _ in range(n)]


def blank(k,v,d):
    w={key:zeros(v if key=="E" else k if key=="P" else d,v if key=="U" else d)
       for key in "EPQKVOU"}
    for i in range(d):w["O"][i][i]=w["V"][i][i]=1
    return w


def store_column(w,j,z):
    for i,c in enumerate(z):w["U"][i][j]=-c


def square_poly(indices):
    a=[1]
    for x in indices:
        for _ in range(2):
            b=[0]*(len(a)+1)
            for i,t in enumerate(a):
                b[i]-=x*t
                b[i+1]+=t
            a=b
    return a


def evaluate(a,x):
    return sum(v*x**k for k,v in enumerate(a))


def incorporate(dest,h,p):
    for i,v in enumerate(p):dest[i]+=h*v


def flat(n,masks,split=None):
    """Three-token constant d=9. If split supplied, assume bipartite contacts."""
    m=n+len(masks)
    w=blank(3,m+1,9)
    for t in range(m):
        if split is None:
            p=list(range(5 if t<n else 3))
            block=0 if t<n else 5
            w["E"][t][block:block+len(p)]=[t**i for i in p]
        else:
            block=0 if t<split else 3 if t<n else 6
            w["E"][t][block:block+3]=[1,1<<t,F(1,1<<t)]
    for j in range(m):
        if j<n:
            z=[1,0,0,0,0,1,0,0,0] if split is None else [1,0,0]*3
        elif split is None:
            neighbors=masks[j-n]
            require(1<=len(neighbors)<=2,"nonempty at most two")
            z=[0]*9
            incorporate(z,2,square_poly(neighbors))
            z[0]+=1
            tail=[5*v for v in square_poly([j])]
            tail[0]-=2
            z[5:8]=tail
        else:
            z=[3,0,0,3,0,0,-22,F(10,1<<j),10<<j]
            used=set()
            for t in masks[j-n]:
                block=0 if t<split else 3
                require(block not in used,"bipartite sides required")
                z[block:block+3]=[-7,F(4,1<<t),4<<t]
                used.add(block)
        store_column(w,j,z)
    return w


def L2(s,t,R):
    # Canonical Taylor cutoff. The first omitted tail costs <= 1/256.
    L=128*R
    order=(256*L).bit_length()-1
    total=term=F(1)
    for j in range(1,order+1):
        term*=F(s-t,R*j)
        total+=term
    return F((4*L*total)//1,8)


def star(n,edges,loops=(),anchor=False):
    """ORDER star, or the corresponding three-low-token rank obstruction."""
    m=n+int(anchor)
    k=3+int(anchor)
    d=1
    while d<m+1+k:d*=4
    R=1<<m.bit_length()
    L=128*R
    H=4*L*R
    w=blank(k,m+1,d)
    for t in range(m+1):w["E"][t][t]=1
    for i in range(k):w["P"][i][m+1+i]=1
    w["Q"][m][0]=isqrt(d)
    for t in range(m):w["K"][t][0]=F(t,R)
    for s in range(n):
        z=[0]*d
        z[m+1]=-L
        for t in range(n):
            z[t]=L//2+(1-2*int(s in loops)) if t==s else (
                L2(s,t,R)-6 if t<s and (t,s) in edges else 2*L)
        if anchor:
            z[n]=H
            z[m+3]=-H
        store_column(w,s,z)
    if anchor:store_column(w,n,[-1]*n+[10])
    return w


def polynomial(n,edges):
    """K=4, d=16. One edge direction per column and a separate anchor test."""
    a=n
    m=n+1
    v=max(m+1,len(edges)+2)
    R=1<<m.bit_length()
    L=128*R
    H=4*L*R
    w=blank(4,v,16)
    for t in range(m):w["E"][t][:8]=[t**j for j in range(7)]+[int(t==a)]
    w["E"][m][8]=1
    w["Q"][8][0]=4
    w["K"][1][0]=F(1,R)
    for i in range(4):w["P"][i][9+i]=1
    slots=[j for j in range(v) if j!=m]
    for j in slots:store_column(w,j,[-1,0,0,0,0,0,0,11])
    for j,(t,s) in zip(slots,edges):
        require(t<s<a,"edge orientation")
        points=(t,s,a)
        C=(s-t)**2*(a-s)**2*(a-t)**2
        wanted={s:L//2+1,t:L2(s,t,R)-6,a:H}
        z=[0]*16
        incorporate(z,2*L*C,square_poly(points))
        for z0 in points:
            block=square_poly([h for h in points if h!=z0])
            h=evaluate(block,z0)
            require(C%h==0,"dyadic multiplier")
            incorporate(z,C//h*wanted[z0],block)
        for x in range(m):
            value=evaluate(z,x)
            require(value==C*wanted[x] if x in wanted else value>=2*L*C,"interpolation")
        z[9]=-C*L
        z[11]=-C*H
        store_column(w,j,z)
    return w,32+13*(R.bit_length()-1)


def integer_weights(w):
    def grid(x):
        raw=F(x)*fp.ONE
        require(raw.denominator==1 and fp.rn(int(raw))==raw,"binary32 weight")
        return int(raw)
    return {k:[[grid(x) for x in r] for r in mat] for k,mat in w.items()}


@lru_cache(None)
def nearest(x,p):
    """Round a rational to p significant binary digits, nearest even, no exponent bound."""
    x=F(x)
    if not x:return F(0)
    if x<0:return -nearest(-x,p)
    h=x.numerator.bit_length()-x.denominator.bit_length()
    if F(2)**h>x:h-=1
    step=F(2)**(h+1-p)
    return round(x/step)*step


@lru_cache(None)
def negative_exp(t,p):
    total=term=F(1)
    require(-1<=t<=0,"score range")
    for k in range(1,256):
        term*=F(t,k)
        previous=total
        total+=term
        if nearest(total,p)==nearest(previous,p):return nearest(total,p)
    raise ArithmeticError("inconclusive exponential")


def full_custom(w,x,p):
    """Unfused scalar execution for the variable precision witnesses."""
    def rnd(t):return nearest(t,p)
    def total(row):
        y=0
        for v in row:
            if v:y=rnd(y+v)
        return y
    def dot(a,b):
        return total(rnd(u*v) for u,v in zip(a,b,strict=True) if u and v)
    def linear(a,M):return [dot(a,c) for c in zip(*M,strict=True)]
    def add(a,b):return [rnd(u+v) for u,v in zip(a,b,strict=True)]
    rows=[add(w["E"][t],r) for t,r in zip(x,w["P"],strict=True)]
    q=linear(rows[-1],w["Q"])
    d=isqrt(len(q))
    require(d*d==len(q),"perfect-square head")
    scores=[rnd(F(dot(q,linear(r,w["K"])),d)) for r in rows]
    terms=[negative_exp(rnd(s-max(scores)),p) for s in scores]
    D=total(terms)
    probs=[rnd(u/D) for u in terms]
    v=linear(probs,[linear(r,w["V"]) for r in rows])
    return linear(add(rows[-1],linear(v,w["O"])),w["U"])


def verify(w,m,wrong,precision=None):
    if precision is None:w=integer_weights(w)
    else:
        require(all(nearest(x,precision)==x for a in w.values() for row in a for x in row),
                "representability")
    count=negative=0
    for low in product(range(m),repeat=len(w["P"])-1):
        seq=low+(m,)
        scores=fp.forward(w,seq) if precision is None else full_custom(w,seq,precision)
        gap=scores[m]-max(t for j,t in enumerate(scores) if j!=m)
        require(gap!=0 and bool(gap<0)==bool(wrong(*low)),"witness failed "+str(low))
        count+=1
        negative+=int(gap<0)
    return count,negative


def run():
    output={}
    def add(name,pair):
        current=output.setdefault(name,dict(models=0,inputs=0,bad=0))
        current["models"]+=1
        current["inputs"]+=pair[0]
        current["bad"]+=pair[1]
    for n in range(1,4):
        for edges in simple(n):
            for flags in range(1<<n):
                loops={t for t in range(n) if flags>>t&1}
                def bad(i,j):return (j,i) in edges or (i==j and i in loops)
                add("O1_fp32",verify(star(n,edges,loops),n,bad))
            masks=blockers(n,edges)
            forbidden=set(conflicts(n,masks))
            add("flat9_fp32",verify(flat(n,masks),n+len(masks),lambda i,j:frozenset((i,j)) in forbidden))
            def ternary(i,j,k):
                return n not in (i,j,k) or (k==n and (j,i) in edges)
            add("anchor_fp32",verify(star(n,edges,anchor=True),n+1,ternary))
            w,p=polynomial(n,edges)
            add("poly16_variable",verify(w,n+1,ternary,p))
    for left,right in ((1,1),(1,2),(2,2),(3,3)):
        n=left+right
        masks=list(product(range(left),range(left,n)))+[(j,) for j in range(n)]
        forbidden=set(conflicts(n,masks))
        add("exp9_fp32",verify(flat(n,masks,left),n+len(masks),lambda i,j:frozenset((i,j)) in forbidden))
    # Additional nontrivial sizes for which the vocabulary includes high output-only rivals.
    for n in (4,5):
        edges=list(combinations(range(n),2))
        w,p=polynomial(n,edges)
        add("poly16_variable",verify(w,n+1,lambda i,j,k:
                n not in (i,j,k) or (k==n and (j,i) in edges),p))
    return output


if __name__=="__main__":
    doc=json.dumps(run(),indent=2)+"\n"
    path=Path(__file__).with_name("networks.json")
    if path.exists():require(path.read_text(encoding="utf8")==doc,"changed")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(doc)
    print(doc)
