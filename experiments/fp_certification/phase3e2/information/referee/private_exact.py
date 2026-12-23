"""One fixed hidden point, uniform mass. No model or archive access.

The two-axis algorithm handles binary-encoded parameters. The multi-short-axis
routine is a finite pseudo-polynomial oracle for testing the Kraft formula.
"""
from fractions import Fraction as F
from math import prod


def _check(b,why):
    if not b:
        raise ValueError(why)


def _cap_power(L,h,M):
    r=1
    a=min(L,M)
    while h and r<M:
        if h & 1:
            r=min(M,r*a)
        h//=2
        a=min(M,a*a)
    return r


def squares(z,h):
    if h==0:
        _check(not z,"nonempty zero-bin plan")
        return 0
    quotient,remainder=divmod(z,h)
    return quotient*quotient*h+(2*quotient+1)*remainder


def _marginals(price,d):
    # Number of d,3d,5d,... strictly below and at most price, respectively.
    return (price+d-1)//(2*d),(price+d)//(2*d)


def _at(M,c,q,L,a):
    h=L*(q-a)
    lower=0
    upper=c*(2*M-1)
    while lower<upper:
        price=(lower+upper)//2
        feasible=a*_marginals(price,1)[1]+h*_marginals(price,c)[1]>=M
        if feasible:
            upper=price
        else:
            lower=price+1
    price=lower
    al,ah=_marginals(price,1)
    bl,bh=_marginals(price,c)
    rest=M-a*al-h*bl
    _check(0<rest<=a*(ah-al)+h*(bh-bl),"marginal boundary")
    # Fill available ties in the coefficient-1 boxes first. The remaining
    # equally cheap choices may be taken in order in the coefficient-c boxes.
    u=a*al+min(rest,a*(ah-al))
    cost=squares(u,a)+c*squares(M-u,h)
    phi1=al*(price-al)
    phic=bl*(price-c*bl)
    _check(cost==price*M-a*phi1-h*phic,"dual charge")
    return cost,u,price


def short(M,c,L,b):
    """Value and compressed optimizer for a designated axis and a short axis.

    q top buckets, a of type A with u symbols in total. Use a balanced
    allocation across the A buckets and ask the short coordinate there.
    Allocate M-u across L(q-a) balanced sub-buckets; every L sub-buckets
    form one top bucket of type B. Ignore empty buckets.
    """
    _check(all(type(x) is int for x in (M,c,L,b)) and M>=1 and L>=2 and 1<=c<=L and b>=0,
           "positive lengths, L>=2, c<=L, nonnegative budget")
    if b==0:
        return F(c*M),None
    q=_cap_power(L,b-1,M)
    if q==M:
        return F(1),dict(q=q,a=M,u=M,price=1)
    left,right=0,q
    while left<right:
        mid=(left+right)//2
        if _at(M,c,q,L,mid)[0] <= _at(M,c,q,L,mid+1)[0]:
            right=mid
        else:
            left=mid+1
    a=left
    cost,u,price=_at(M,c,q,L,a)
    if a:
        _check(_at(M,c,q,L,a-1)[0]>cost,"leftmost optimum")
    if a<q:
        _check(_at(M,c,q,L,a+1)[0]>=cost,"local optimum")
    return F(cost,M),dict(q=q,a=a,u=u,price=price)


def kraft(M,other,L,b):
    """Bounded small-domain implementation of the multi-short-axis formula."""
    _check(all(type(x) is int for x in (M,L,b,*other)) and M>0 and b>=0 and
           L>=2 and all(1<=x<=L for x in other),"invalid short axes")
    c=sorted(other,reverse=True)
    h=len(c)
    if b>=h and _cap_power(L,b-h,M)==M:
        return F(1)
    _check(M<=100 and _cap_power(L,b,20001)<=20000,"small-domain validation only")
    slots=L**b
    modes=[(L**j,prod(c[j:])) for j in range(min(h,b)+1)]
    dp=[[0]*(slots+1)]
    infinity=M*M*prod(c)+1
    for i in range(1,M+1):
        frontier=[infinity]*(slots+1)
        for total in range(1,slots+1):
            for cost,wt in modes:
                if cost>total:
                    continue
                remaining=total-cost
                for take in range(1,i+1):
                    frontier[total]=min(frontier[total],take*take*wt+dp[i-take][remaining])
        dp.append(frontier)
    _check(dp[M][slots]<infinity,"unattainable strategy")
    return F(dp[M][slots],M)


def adaptive_ratio(L):
    _check(type(L) is int and L>=2,"information alphabet")
    return 1-F(L-2,8*L*L-3*L-2)


def fixed_ratio(L):
    _check(type(L) is int and L>=2,"information alphabet")
    return 1-F(L-2,10*L*L-5*L-2)
