"""Exact independent checks for the information referee. No learned input data."""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement,product
from math import prod
from pathlib import Path
from random import Random
import json
import psutil

from . import private_exact as p
from .. import strategy


def need(x,note):
    if not x:
        raise ArithmeticError(note)


@lru_cache(maxsize=12000)
def all_trees(dims,L,b):
    """I4, via ordered children and a fixed-size one-dimensional convolution."""
    N=prod(dims)
    best=N*N
    if b==0 or N==1:
        return best
    for i,n in enumerate(dims):
        if n==1:
            continue
        sub=[0]+[all_trees(tuple(sorted((*dims[:i],j,*dims[i+1:]))),L,b-1)
                     for j in range(1,n+1)]
        # Previous uses exactly one nonempty child. Any subsequent step
        # assigns a new last child of positive length.
        previous=sub
        for count in range(2,min(L,n)+1):
            current=[0]*(n+1)
            for total in range(count,n+1):
                current[total]=min(previous[total-j]+sub[j] for j in range(1,total-count+2))
            best=min(best,current[n])
            previous=current
    return best


def quadratic(M,h):
    z,r=divmod(M,h)
    return (h-r)*z*z+r*(z+1)**2


def P2(M,L,b):
    q=L**(b-1)
    T=q*L
    if L==2:
        return F(quadratic(M,q),M)
    if M<=q:
        return F(1)
    if M<T:
        return 2-F((T-M)//(L-1),M)
    return F(2*quadratic(M,T),M)


def private():
    counter=Counter()
    for L in range(2,6):
        for number in range(4):
            for seq in combinations_with_replacement(range(1,L+1),number):
                for M,b in product(range(1,10),range(4)):
                    n=M*prod(seq)
                    exact=F(all_trees(tuple(sorted((M,*seq))),L,b),n)
                    need(exact==p.kraft(M,seq,L,b),("Kraft",L,M,seq,b))
                    counter["kraft"]+=1
                    if number==1:
                        need(exact==p.short(M,seq[0],L,b)[0],("short",L,M,seq,b))
                        counter["via_tree_short"]+=1
        all_trees.cache_clear()
    # Recompute P1 from scratch by arbitrary integer compositions. No
    # convexity, price, counts of bucket types, or assumed short formula.
    bound=72
    for L in range(2,16):
        for c in range(1,L+1):
            g=[min(t*t,c*quadratic(t,L)) for t in range(bound+1)]
            dp=g[:]
            q=b=1
            while True:
                for M in range(1,bound+1):
                    value,_=p.short(M,c,L,b)
                    need(F(dp[M],M)==value,("P1 vs price",M,c,L,b))
                    counter["direct_compositions"]+=1
                    if c==2:
                        need(value==P2(M,L,b),("P2",M,L,b))
                        counter["P2"]+=1
                if q>=bound:
                    break
                for _ in range(min(q*L,bound)-q):
                    dp=[min(dp[n-i]+g[i] for i in range(n+1)) for n in range(bound+1)]
                q*=L
                b+=1
    rng=Random(64147)
    for _ in range(640):
        L=rng.randrange(2,1000)
        M=rng.getrandbits(80)+1
        b=rng.randint(1,35)
        need(p.short(M,2,L,b)[0]==P2(M,L,b),"large size")
        counter["large"]+=1
    need(p.short(10**45,7,8,10**130)[0]==1,"budget saturation")
    return dict(counter)


def partitions(n,slots,mn=1):
    if n>=mn:
        yield (n,)
    if slots>1:
        for i in range(mn,n//2+1):
            for tail in partitions(n-i,slots-1,i):
                yield (i,*tail)


def stopped():
    out=Counter()
    examples=[]
    for L in range(2,15):
        n=4*L
        r1,r2=4,F(3,2)+F(1,L)
        d1,d2=n-r1,n-r2
        eps=1-p.adaptive_ratio(L)
        joint=1-p.fixed_ratio(L)
        need(eps>=joint and (eps==joint)==(L==2),"change of quantifiers")
        # For the adaptive case, after a long-axis first question, stop at
        # budget one iff unresolved volume >4, else require one further cut.
        best=None
        for sizes in partitions(2*L,L):
            if len(sizes)<2:
                continue
            p1=F(sum(t*t for t in sizes),L)
            p2=F(sum(min(t*t,2*quadratic(t,L)) for t in sizes),2*L)
            u=sizes.count(1)
            need(p1>=4+F(2*u,L) and p2>=2-F(u,2*L),"P3 coupled lower bounds")
            normalized=raw=F(0)
            for t in sizes:
                if t>2:
                    loss,den=2*t-r1,d1
                else:
                    loss,den=t-r2,d2
                normalized+=F(t,2*L)*(F(loss,den)-eps)
                raw+=F(t,2*L)*(loss-eps*den)
            need(normalized>=0 and raw>=0,("adaptive lower bound",L,sizes,normalized,raw))
            if raw==0:
                out["adaptive_tight"]+=1
                need(all(t==2 for t in sizes),"unexpected tight first split")
            out["long_first"]+=1
            best=raw if best is None else min(best,raw)
        need(best==0,"sharpness")
        # An initial short-axis question is a unique binary split.
        if L>2:
            need(F(2*L-4,d1)>=eps,"short first")
            mu=2*L*(L-1)*joint
            small=mu.numerator//mu.denominator
            large=-((-mu.numerator)//mu.denominator)
            mix=mu-small
            plans=((small,1-mix),(large,mix))
            expect1=expect2=F(0)
            for singles,weight in plans:
                sizes=[1]*singles+[3]*singles+[2]*(L-2*singles)
                need(len(sizes)==L and sum(sizes)==2*L,"P3 interpolation")
                expect1+=weight*F(sum(t*t for t in sizes),L)
                expect2+=weight*F(sum(min(t*t,2*quadratic(t,L)) for t in sizes),2*L)
            need((expect1-r1)/d1==(expect2-r2)/d2==joint,"fixed stopping sharpness")
            out["fixed_tight"]+=1
            if L<7:
                examples.append(dict(L=L,fixed=str(1-joint),responsive=str(1-eps),mean=str(mu)))
    return dict(counts=dict(out),examples=examples)


def deterministic():
    counter=Counter()
    # Sample the original algorithm. The analytical benchmark independently
    # enumerates simultaneous counts rather than assuming the algorithm's DP.
    rng=Random(88231)
    for L in (*range(2,601),4096,10**12+1,10**30+5):
        K=L*L-L+1
        choices=[(K,L*L+1)]
        if L>2:
            choices.append((K,(L-1)**2+1))
        for _ in range(5):
            xs=(K,L*L+1,(L-1)**2+1)
            choices.append(tuple(max(1,x+rng.randint(-3,3)) for x in xs))
        for pos,dims in enumerate(choices):
            caps=tuple(next(k for k in range(16) if L**k>=n) for n in dims)
            values=[prod(dims)]*(sum(caps)+1)
            for ex in product(*(range(z+1) for z in caps)):
                size=prod((n-1)//L**a+1 for n,a in zip(dims,ex))
                values[sum(ex)]=min(size,values[sum(ex)])
            need(values==[f for f,_ in strategy.optimal(dims,L)],"I1 program")
            for repaired in (True,False):
                rule=strategy.anytime(dims,L,repaired)
                lengths=list(dims)
                r=F(1)
                for j,i in enumerate(rule,1):
                    rates=[(F((n+L-1)//L,n),a) for a,n in enumerate(lengths) if n>1]
                    y,selector=min(rates)
                    if repaired and y>F(L+1,L**2+1) and K in lengths:
                        selector=lengths.index(K)
                    need(i==selector,"trigger or tie order")
                    lengths[i]=(lengths[i]-1)//L+1
                    r=min(r,F(prod(dims)-prod(lengths),prod(dims)-values[j]))
                    counter["stops"]+=1
                limit=1-F(1,L*(L**2+1)) if repaired or L==2 else 1-F(L-2,(L**2-2*L+2)*L*(L-1))
                need(r>=limit,("path",dims,L,repaired,r,limit))
                if (repaired and pos==0) or (not repaired and L>=3 and pos==1):
                    need(r==limit,"critical family")
                    counter["sharp"]+=1
            counter["shapes"]+=1
    return dict(counter)


def run():
    return dict(private=private(),stopping=stopped(),deterministic=deterministic(),
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__),Path(p.__file__),Path(strategy.__file__))})


if __name__=="__main__":
    psutil.Process().cpu_affinity([17])
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=run()
    out=Path(__file__).with_name("math_results.json")
    if args.write:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    need(result==json.loads(out.read_bytes()),"math drift")
    print(result)
