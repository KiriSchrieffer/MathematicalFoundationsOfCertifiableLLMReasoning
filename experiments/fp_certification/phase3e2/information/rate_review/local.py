"""All positive potential scales for a finite family of rational area fractions.

Within a segment separated by a breakpoint, the difference has the form
constant + A*t+B*log(t). All possible maxima are isolated rationally.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F


K=F(3,4)
T=1+K


def check(ok,why):
    if not ok:
        raise ArithmeticError(why)


def log_series(z,n=13):
    # For 1 <= z <= 2, 2 atanh((z-1)/(z+1)).
    check(1<=z<=2,"normalized argument")
    p=(z-1)/(z+1)
    t=p
    lo=F(0)
    for j in range(n):
        lo+=2*t/(2*j+1)
        t*=p*p
    return lo,lo+2*t/((2*n+1)*(1-p*p))


LOG2=log_series(F(2))


@lru_cache(maxsize=16000)
def log_bound(z):
    z=F(z)
    check(z>0,"nonpositive log")
    shift=z.numerator.bit_length()-z.denominator.bit_length()
    reduced=z/F(2)**shift
    if reduced<1:
        reduced*=2
        shift-=1
    lower,upper=log_series(reduced)
    a,b=LOG2 if shift>=0 else LOG2[::-1]
    return lower+shift*a,upper+shift*b


ETA=(K-log_bound(T)[1],K-log_bound(T)[0])


def stat(u,mass,t):
    # Phi_u(mass*t)/price and d/dt coefficients alpha+beta/t.
    z=mass*t/u
    if z<=1:
        return mass*t,mass*t,mass,0
    l,h=log_bound(z)
    if z<=T:
        term=1+(u-1)*z
        return term+l,term+h,(u-1)*mass/u,1
    return (u*(1+l)+(u-1)*ETA[0],u*(1+h)+(u-1)*ETA[1],F(0),u)


def branches(u,a):
    if u==1:
        return 1,"single"
    c=u-a
    if a<1:
        return 1,"tiny_selected"
    if c<=F(3,8):
        return u,"all_to_selected"
    if c<1:
        return u-1,"one_to_complement"
    return (a+F(1,2)).__floor__(),"interior"


def case(u,p,counters):
    L=(1/p).__ceil__()
    a=p*u
    k,kind=branches(u,a)
    counters[kind]+=1
    child=[(k,a)]
    if u>k:
        child.append((u-k,u-a))
    # Independent exact integer check of the base multiplicative inequality.
    ratio=(a/k)**k
    if k<u:
        ratio*=((u-a)/(u-k))**(u-k)
    check(ratio*L>=1,("base potential",u,p,k))
    breaks={F(1),T}
    for n,x in child:
        breaks.update((n/x,n*T/x))
    grid=sorted(breaks)
    candidates=set(grid)
    for l,r in zip([F(0)]+grid,grid+[grid[-1]*2]):
        test=(l+r)/2
        _,_,A,B=stat(u,F(u),test)
        for n,x in child:
            _,_,a0,b0=stat(n,x,test)
            A-=a0
            B-=b0
        if A<0 and B>0 and l < -B/A < r:
            candidates.add(-B/A)
            counters["interior_critical_points"]+=1
    # t -> 0 gives zero. Beyond the largest breakpoint the derivative
    # vanishes, since both sides have the same total multiplicity.
    for t in candidates:
        counters["scales_tested"]+=1
        if u==1 and p*L==1 and p*t>=1:
            counters["symbolically_equal"]+=1
            continue
        _,high,_,_=stat(u,F(u),t)
        for n,x in child:
            low,_,_,_=stat(n,x,t)
            high-=low
        check(high<=log_bound(F(L))[0],("local witness",u,p,k,t,high))


def run():
    freq=Counter()
    check(F(21,32)<LOG2[0] and ETA[1]+F(1,2)<LOG2[0],"main constants")
    check(-log_bound(F(39,64))[0]<F(1,2),"near-zero remainder")
    check(sum(2*F(5,9)**(2*i+1)/(2*i+1) for i in range(4))==F(41893120,33480783)>F(5,4),
          "four-term lower estimate")
    for d in range(2,22):
        for u in range(1,18):
            for i in range(1,d):
                if F(i,d).denominator==d:
                    case(u,F(i,d),freq)
    for u in (2,3,5,13,20,63,128,257):
        for c in (F(3,8),F(1),F(3,2)):
            for eps in (-F(1,1024),0,F(1,1024)):
                if 0<c+eps<u:
                    case(u,1-(c+eps)/u,freq)
    return dict(freq)


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    print(run())
