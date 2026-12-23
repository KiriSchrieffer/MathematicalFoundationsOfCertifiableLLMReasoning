"""Exact randomized stopping and two-root witnesses; use no experiment data."""
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter
from functools import cache
from math import ceil
from .general_check import require,record
from .private_check import balanced,expected_binary


def parts(n,k,minimum=1):
    if n>=minimum:yield (n,)
    if k>1:
        for i in range(minimum,n//2+1):
            for tail in parts(n-i,k-1,i):yield (i,)+tail


def pareto(L):
    # First and second expected residuals under a uniform target and an
    # arbitrary deterministic first partition, with optimal continuation.
    best1=F(4)
    best2=expected_binary(2*L,L,2)
    exposure=4*L
    def relative(a,b):
        return (a-best1)/(exposure-best1),(b-best2)/(exposure-best2)
    yield relative(2*L,2)
    for sizes in parts(2*L,L):
        if len(sizes)==1:continue
        u=sizes.count(1)
        a=F(sum(x*x for x in sizes),L)
        b=F(sum(min(x*x,2*balanced(x,L)) for x in sizes),2*L)
        d,e=relative(a,b)
        require(d>=F(u,2*L*(L-1)) and e>=F(L-2-u,8*L*L-3*L-2),"per-action inequalities")
        yield d,e


def forecast(L):
    target=F(L-2,10*L*L-5*L-2)
    avg=2*L*(L-1)*target
    require(0<=avg and 2*ceil(avg)<=L,"mixture support")
    return target,avg


def verify_private():
    tested=0
    examples=[]
    for L in range(3,21):
        delta,avg=forecast(L)
        d0,d1=avg.numerator//avg.denominator,ceil(avg)
        alpha=avg-d0
        def mass(h):
            # Explicit lengths, not just the two affine inequalities.
            sizes=[1]*h+[3]*h+[2]*(L-2*h)
            require(sum(sizes)==2*L and len(sizes)==L and max(sizes)<=L,"three-step certificate")
            return F(sum(x*x for x in sizes),L),F(sum(x*(1 if x==1 else 2) for x in sizes),2*L)
        one,two=((1-alpha)*x+alpha*y for x,y in zip(mass(d0),mass(d1),strict=True))
        require((one-4)/(4*L-4)==(two-expected_binary(2*L,L,2))/(4*L-expected_binary(2*L,L,2))
                ==delta,"simultaneous upper bound")
        # A budget distribution dual, whose loss is >=delta for every first move.
        lam=F(2*L*(L-1),10*L*L-5*L-2)
        for x,y in pareto(L):
            tested+=1
            require(lam*x+(1-lam)*y>=delta,"private budget dual")
        if L<7:examples.append(dict(L=L,ratio=str(1-delta),mean_singletons=str(avg),mix_on=[d0,d1]))
    for L in [*range(3,10000),10**18+3,10**72]:
        forecast(L)
    return dict(first_partitions=tested,examples=examples)


def two_root_policy():
    # All placements of at most two distinct obstacles in two roots of size three.
    choices=list(product(range(3),repeat=2))
    values=Counter()
    for size in range(3):
        for hidden in combinations(range(6),size):
            key=tuple(sorted(hidden))
            root=[{x-3*i for x in hidden if x//3==i} for i in range(2)]
            losses=[]
            for order in choices:
                count=budget=0
                pending=[]
                for item,pos in zip(root,order,strict=True):
                    if not item:continue
                    budget+=1
                    count+=int(pos in item)
                    residual=item-{pos}
                    if residual:pending.append(residual)
                for row in pending:
                    if budget<3:
                        count+=len(row)
                        budget+=1
                    else:count+=2
                losses.append(count)
            values[key]=F(sum(losses),len(losses))
    require(max(values.values())==F(22,9),"two-root mixture")

    # Uniform prior on one obstacle in each root. Every first split
    # and every remaining root choice is independently minimized.
    @cache
    def exact(lengths,b):
        if not b:return F(sum(lengths))
        best=F(sum(lengths))
        for i,n in enumerate(lengths):
            for h in range(1,n):
                a=lengths[:i]+(h,)+lengths[i+1:]
                z=lengths[:i]+(n-h,)+lengths[i+1:]
                best=min(best,(h*exact(a,b-1)+(n-h)*exact(z,b-1))/n)
        return best
    require(exact((3,3),3)==max(values.values()),"two-root uniform lower")
    return dict(placements=len(values),coins=len(choices),minimax=str(max(values.values())),
                by_residual=dict(Counter(str(v) for v in values.values())))


if __name__=="__main__":
    output=dict(stopping=verify_private(),two_root=two_root_policy())
    record("stopping_check.json",output)
    print(output)
