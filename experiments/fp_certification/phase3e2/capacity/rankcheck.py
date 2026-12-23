"""Exact rational-rank checks for RANK.md; no floating singular values."""
from collections import Counter
from hashlib import sha256
from itertools import product
from math import factorial,comb
from pathlib import Path
from random import Random
import argparse
import json


def rank(rows):
    a=[[(r>>j)&1 for j in range(len(rows))] for r in rows]
    n=len(a)
    i=0
    for j in range(n):
        pivot=next((p for p in range(i,n) if a[p][j]),None)
        if pivot is None:
            continue
        a[i],a[pivot]=a[pivot],a[i]
        for p in range(i+1,n):
            if a[p][j]:
                x,y=a[p][j],a[i][j]
                for s in range(j+1,n):
                    a[p][s]=y*a[p][s]-x*a[i][s]
                a[p][j]=0
        i+=1
    return i


def balanced(n,k):
    q,r=divmod(n,k)
    return q*q*k+(2*q+1)*r


def expected(n,k):
    q,a=divmod(n,k)
    permutations=factorial(n)
    classes=factorial(q)**(k-a)*factorial(q+1)**a
    balanced=permutations//(classes*factorial(k-a)*factorial(a))
    if k==2 and a:
        balanced+=n*comb(n-1,q)
    return balanced


def all_masks(n):
    choices=[[((x>>i)<<(i+1)) | (x&((1<<i)-1)) for x in range(1<<(n-1))] for i in range(n)]
    return product(*choices)


def verify(rows):
    s=len(rows)
    r=rank(rows)
    T=s*s-sum(a.bit_count() for a in rows)
    U=sum(((x>>j)^(rows[j]>>i))&1 for i,x in enumerate(rows) for j in range(i))
    for k in range(max(2,r),s+1):
        residue=(k*T-s*s)*(3*k-4)-k*(k-2)*U
        if residue<0 or (k>2 and U and not residue):
            raise ArithmeticError((rows,k,"skew bound"))
        if T<balanced(s,k):
            raise ArithmeticError((rows,k,"integer bound"))
    return r,T


def scan(n):
    hits=Counter()
    total=0
    for rows in all_masks(n):
        total+=1
        r,T=verify(rows)
        for k in range(max(2,r),n+1):
            hits[k]+=T==balanced(n,k)
    if any(hits[k]!=expected(n,k) for k in range(2,n+1)):
        raise ArithmeticError("unexpected extremal count")
    return dict(order=n,checked=total,labelled_extremizers=dict(hits))


def weights(max_n=4,repeats=3):
    total=0
    for n in range(2,max_n+1):
        for rows in all_masks(n):
            r=max(2,rank(rows))
            gaps=[(i,j) for i in range(n) for j in range(n) if (rows[i]>>j)&1==0]
            for w in product(range(1,repeats+1),repeat=n):
                loss=sum(w[i]*w[j] for i,j in gaps)
                if loss<balanced(sum(w),r):
                    raise ArithmeticError((w,rows,r,loss))
                total+=1
    return total


def random_masks(ncases):
    rng=Random(917)
    for _ in range(ncases):
        s=rng.randint(6,18)
        k=rng.randint(2,s-1)
        order=list(range(s))
        rng.shuffle(order)
        rows=[sum(1<<j for j in range(s) if order[i]%k!=order[j]%k) for i in range(s)]
        if rng.randrange(3)==0:
            rows=[rng.getrandbits(s)&~(1<<i) for i in range(s)]
        else:
            for _ in range(rng.randrange(s)):
                i,j=rng.sample(range(s),2)
                rows[i]^=1<<j
        verify(rows)
    return ncases


def full():
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                zero_diagonal=[scan(n) for n in range(2,6)],
                weighted=weights(), larger_random=random_masks(2000))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=full()
    output=Path(__file__).parent/"results"/"rank.json"
    if args.write:
        with output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
    elif json.loads(output.read_bytes())!=json.loads(json.dumps(result)):
        raise ArithmeticError("rank experiment drift")
    print(result)
