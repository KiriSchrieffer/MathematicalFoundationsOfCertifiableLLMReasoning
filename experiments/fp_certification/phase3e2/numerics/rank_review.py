"""Independent filter for the extremal statement in capacity/RANK.md.

All small T candidates are selected from binary row spaces. Nonzero modular
minors exclude them over R. Explicit partitions and source/sink constructions
describe survivors. We never infer a real-rank upper bound from a finite field.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def rowspaces(n,k):
    """Enumerate each k-dimensional binary subspace once in RREF."""
    for pivots in combinations(range(n),k):
        free=[(i,1<<b) for i,p in enumerate(pivots) for b in range(p+1,n) if b not in pivots]
        for mask in range(1<<len(free)):
            basis=[1<<i for i in pivots]
            for i,(p,b) in enumerate(free):
                if mask&(1<<i):
                    basis[p]|=b
            span=[0]
            for b in basis:
                span.extend([a^b for a in span])
            yield span


def packets(n,span,limit):
    families=[sorted((n-x.bit_count(),x) for x in span if not x&(1<<i)) for i in range(n)]
    limit-=sum(f[0][0] for f in families)
    if limit<0:
        return
    def rec(i,budget,rows):
        if i==n:
            yield tuple(rows)
            return
        for c,row in families[i]:
            extra=c-families[i][0][0]
            if extra>budget:
                break
            rows.append(row)
            yield from rec(i+1,budget-extra,rows)
            rows.pop()
    yield from rec(0,limit,[])


def high_rank(rows,prime,k):
    """At least one nonzero (k+1)-minor modulo prime implies rank > k over R."""
    support={}
    for row in rows:
        v=[(row>>b)&1 for b in range(len(rows))]
        for i,x in enumerate(v):
            if x:
                if i not in support:
                    if len(support)==k:
                        return True
                    inv=pow(x,-1,prime)
                    support[i]=[(a*inv)%prime for a in v]
                    break
                w=support[i]
                for j in range(i,len(v)):
                    v[j]=(v[j]-x*w[j])%prime
    return False


def partitions(points,k):
    """Generate all unlabelled balanced k-partitions, least unused vertex first."""
    q,a=divmod(len(points),k)
    if k==1:
        yield [points]
        return
    for size in (q,q+1) if a else (q,):
        for others in combinations(points[1:],size-1):
            block=(points[0],*others)
            rest=tuple(u for u in points if u not in block)
            for tail in partitions(rest,k-1):
                yield [block,*tail]


def expected(n,k):
    ones=(1<<n)-1
    def multipartite(parts):
        rows=[0]*n
        for block in parts:
            r=ones^sum(1<<i for i in block)
            for i in block:
                rows[i]=r
        return rows
    for partition in partitions(tuple(range(n)),k):
        yield tuple(multipartite(partition)),"balanced"
    if k==2 and n%2:
        for i in range(n):
            for p in partitions(tuple(j for j in range(n) if j!=i),2):
                rows=multipartite(p)
                yield tuple(rows),"sink"
                rows=[x&~(1<<i) for x in rows]
                rows[i]=ones^(1<<i)
                yield tuple(rows),"source"


def check(n,k):
    q,a=divmod(n,k)
    limit=a*(q+1)**2+(k-a)*q*q
    candidates=set()
    counts=Counter()
    for span in rowspaces(n,k):
        counts["spaces"]+=1
        for rows in packets(n,span,limit):
            counts["visits"]+=1
            candidates.add(rows)
    if counts["spaces"]!=prod(2**n-2**i for i in range(k))//prod(2**k-2**i for i in range(k)):
        raise ArithmeticError("dimension count")
    counts["unique"]=len(candidates)
    family=dict(expected(n,k))
    if not family.keys()<=candidates:
        raise ArithmeticError("missing explicit witness")
    for rows in candidates:
        if rows in family:
            if n*n-sum(x.bit_count() for x in rows)!=limit or high_rank(rows,3,k):
                raise ArithmeticError("constructed witness failure")
            counts[family[rows]]+=1
        else:
            for prime in (3,5,7,11,13,17,19,23):
                if high_rank(rows,prime,k):
                    counts[f"rejected_mod_{prime}"]+=1
                    break
            else:
                raise ArithmeticError((n,k,rows,"unexcluded matrix"))
    return dict(n=n,r=k,Tmax=limit,**counts)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    paths=[Path(__file__),HERE.parent/"capacity"/"RANK.md"]
    hashes={f.name:sha256(f.read_bytes()).hexdigest() for f in paths}
    tests=[check(n,k) for n in range(3,8) for k in range(2,n)]
    tests.extend(check(8,k) for k in (2,3,4))
    result=dict(sources=hashes,proof="necessary modular rank and explicit witnesses",cases=tests)
    dest=HERE/"results"/"rank_review.json"
    if args.write:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
    elif json.loads(dest.read_bytes())!=result:
        raise ArithmeticError("archive differs")
    print(*tests,sep="\n")


if __name__=="__main__":
    main()
