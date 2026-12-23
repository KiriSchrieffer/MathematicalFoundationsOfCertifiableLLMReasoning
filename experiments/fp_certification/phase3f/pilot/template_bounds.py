"""Conservative analytic screen for the entire constructed K=3 family, in rational units."""
from fractions import Fraction as F
from .base import build,sc,np,ct,need,wire,OUT,archive
import sys

Q=1<<44


def ceil(x):return -(-x.numerator//x.denominator)


def test():
    a=1+F(1,1<<24)
    eta=F(1,1<<150)
    d=64
    g=a**d-1
    kappa=a**(2+3+d)-1
    tail=d*a**(d-1)*eta
    bz=3*a**3*eta+3*a**2*eta
    by=a*(a**d*bz+tail)
    C=2*tail+(1+g)*(6*62+3)*by
    E=9*(kappa+g*(1+kappa))
    # Worst multiplication by the upper denominator factor is <= 2.
    # Inner and outer downward projections each debit at most one tick.
    debit=2*ceil(C*Q)+ceil(E*Q)+2
    need(g<F(1,200000) and kappa<F(1,200000) and C<F(1,1<<60) and debit*10000<Q,"loss envelope")
    # [2.7,2.8] contains exp(1), using sum to 1/4! and a geometric-series tail.
    lo=F(65,24)
    hi=lo+F(1,120)*F(6,5)
    need(F(27,10)<lo<hi<F(28,10) and F(9,25)<1/hi<1/lo<F(19,50),"Taylor")
    need((a**6/(2-a)**3-1)*9<F(108,1<<24) and
         (1-(2-a)**6/a**3)*9<F(108,1<<24),"actual relative")
    margins=[]
    count=0
    with build() as lib:
        fn=lib.weight_batch
        fn.argtypes=[ct.c_int,sc.ac._arr(np.uint64),sc.ac._arr(np.uint64),ct.c_int,sc.ac._arr(np.int64)]
        fn.restype=ct.c_int
        for p in range(5,59):
            z=np.zeros((2,2),np.int64)
            need(fn(p,lib.grid,np.asarray([0,1<<p],np.uint64),2,z)==0,"grid")
            (low,high),(l,r)=z.tolist()
            need(low==high==Q and 25*l>=9*Q and 50*r<=19*Q and l<=r,"interval containment")
            margins.append((l,r))
            count+=1
    min_scaled=6*Q//25-3*debit
    need(min_scaled>=16,"decision")
    return dict(matrices=sum(m//2 for m in range(2,63)),shift_cases=count,
         width_max=d,scale=Q,lower_at_zero_score=min(t[0] for t in margins),
         upper_at_zero_score=max(t[1] for t in margins),ticks_C=ceil(C*Q),
         ticks_E=ceil(E*Q),debit_per_position=debit,certified_ticks_at_least=min_scaled,
         unit_exp_taylor=[str(lo),str(hi)],strict_threshold=16)


if __name__=="__main__":
    result=test()
    archive(OUT/"template_bounds.json",wire(result),"--save" in sys.argv)
    print(result)
