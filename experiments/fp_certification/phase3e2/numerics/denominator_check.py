"""Independent exact tiling proof, without generating denominator breakpoints."""
from fractions import Fraction as F
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require

I=fp.ONE


def bounds(values):
    require(2<=len(values)<=32 and max(values)==I,"exponentials")
    u=F(1,1<<24)
    for x in values:
        require(type(x) is int and 0<=x<=I and fp.rn(x)==x,"format")
    a=b=F(values[0])
    for x in values[1:]:
        a=(a+x)*(1-u)
        b=(b+x)*(1+u)
    return max(a,F(I)),min(b,F(I*len(values)))


def interval(h,vec):
    """Inverse image of a probability vector, intersected with the envelope."""
    low,high=bounds(h)
    left=right=True
    require(type(vec) is tuple and len(vec)==len(h),"vector shape")
    for x,p in zip(h,vec,strict=True):
        require(type(p) is int and 0<=p<=I and fp.rn(p)==p,"probability format")
        if x==0:
            require(p==0,"zero probability")
            continue
        stride=1
        while p>=stride<<24:
            stride*=2
        a=F(2*I*x,2*p+stride)
        inc=(p//stride)%2==0
        if a>=low:
            left=inc if a>low else left and inc
            low=a
        if p:
            prior=stride//2 if stride>1 and p==stride<<23 else stride
            b=F(2*I*x,2*p-prior)
            inc=(p//prior)%2==0
            if b<=high:
                right=inc if b<high else right and inc
                high=b
    require(low<high or (low==high and left and right),"empty inverse image")
    return low,left,high,right


def verify(h,packet):
    """Require a complete partition including every closed boundary point."""
    lo,hi=bounds(h)
    require(packet and len(packet)<=2*len(h)*(2*len(h)-1)+3,"packet size")
    z=lo
    closed=False
    prior=None
    for vec,d in packet:
        require(type(d) in (int,F),"probe")
        a,l,b,r=interval(h,vec)
        require(a==z and l!=closed,"gap or overlap")
        require((a<d or a==d and l) and (d<b or d==b and r),"probe outside interval")
        if prior is not None:
            require(all(p>=q for p,q in zip(prior,vec,strict=True)) and prior!=vec,"state order")
        prior=vec
        z,closed=b,r
    require(z==hi and closed,"uncovered endpoint")
    return True


def contains_binary(h,vec):
    """Existential over binary32 denominators, without an accumulation claim."""
    a,l,b,r=interval(h,vec)
    guess=fp.up(a.numerator,a.denominator)
    if guess==a and not l:
        guess+=1<<max(0,guess.bit_length()-24)
    return guess<b or guess==b and r
