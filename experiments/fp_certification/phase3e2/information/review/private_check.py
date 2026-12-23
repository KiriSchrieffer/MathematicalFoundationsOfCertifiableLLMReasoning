"""Independent integer DP for privately randomized single-obstacle search."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from random import Random

from .general_check import require,record


def balanced(n,k):
    require(n>0 and k>0,"partition")
    v,r=divmod(n,k)
    return k*v*v+r*(2*v+1)


def expected_binary(M,L,b):
    """Expected residual cardinality on M x 2, not the number certified."""
    require(type(M) is type(L) is type(b) is int and M>=1 and L>=2 and b>=0,"parameters")
    if b==0:return F(2*M)
    q=L**(b-1)
    if L==2:return F(balanced(M,q),M)
    if M<=q:return F(1)
    if M<L*q:
        u=(L*q-M)//(L-1)
        return 2-F(u,M)
    return F(2*balanced(M,L*q),M)


def optimize(n,width,loss):
    """All choices of <=width ordered positive class lengths summing to n."""
    next_row=[0]+[None]*n
    for _ in range(min(n,width)):
        row=next_row
        next_row=[0]+[min(row[left]+loss[total-left] for left in range(total)
                        if row[left] is not None) for total in range(1,n+1)]
    return next_row[-1]


def private_game(L):
    @cache
    def oracle(shape,b):
        if not b:return prod(shape)**2
        incumbent=prod(shape)**2
        for i,n in enumerate(shape):
            if n<2:continue
            outcomes=[None]+[oracle(tuple(sorted(shape[:i]+(size,)+shape[i+1:])),b-1)
                             for size in range(1,n+1)]
            incumbent=min(incumbent,optimize(n,L,outcomes))
        return incumbent
    return oracle


def one_short(M,h,L,b):
    if b==0:return F(h*M)
    q=L**(b-1)
    local=[None]+[min(t*t,h*balanced(t,L)) for t in range(1,M+1)]
    return F(optimize(M,q,local),M)


def enumerated_partition(L):
    # Direct first split, all ordered compositions. Independent of optimize().
    @cache
    def positive(n,k):
        if k==1:return ((n,),)
        return tuple((i,*rest) for i in range(1,n-k+2) for rest in positive(n-i,k-1))
    @cache
    def oracle(shape,b):
        if not b:return prod(shape)**2
        best=prod(shape)**2
        for i,n in enumerate(shape):
            for k in range(2,min(n,L)+1):
                for split in positive(n,k):
                    expense=sum(oracle(shape[:i]+(h,)+shape[i+1:],b-1) for h in split)
                    best=min(best,expense)
        return best
    return oracle


def run():
    checks=short=direct=0
    for L in range(2,10):
        oracle=private_game(L)
        brute=enumerated_partition(L)
        for b in range(5):
            for m in range(1,48):
                trial=F(oracle(tuple(sorted((m,2))),b),2*m)
                require(trial==expected_binary(m,L,b),(m,L,b,trial))
                checks+=1
            for m in range(1,15):
                for h in range(1,L+1):
                    observed=F(oracle(tuple(sorted((m,h))),b),m*h)
                    require(observed==one_short(m,h,L,b),"arbitrary short axis")
                    short+=1
            for m,h in product(range(1,9),range(1,6)):
                require(brute((m,h),b)==oracle(tuple(sorted((m,h))),b),"direct split")
                direct+=1
        oracle.cache_clear()
        brute.cache_clear()
    rng=Random(9561)
    for _ in range(10000):
        L=rng.randrange(2,1<<68)
        b=rng.randrange(2,12)
        Q=L**(b-1)
        for M in (Q+1,L*Q-1,L*Q,L*Q+1,Q,2*Q):
            y=expected_binary(M,L,b)
            require(F(1)<=y<=F(2*M),"large counts")
        require(expected_binary(2*L,L,2)==F(3,2)+F(1,L),"2L family")
    examples=[]
    for L in range(2,9):
        point=expected_binary(2*L,L,2)
        examples.append(dict(permission=L,shape=[2*L,2],deterministic=2,private=str(point)))
    return dict(binary=checks,other_short=short,full_class_compositions=direct,
                big_integer_boundary_checks=60000,unity_examples=examples)


if __name__=="__main__":
    output=run()
    record("private_check.json",output)
    print(output)
