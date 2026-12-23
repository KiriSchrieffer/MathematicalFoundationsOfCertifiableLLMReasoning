"""Pure integer verifier of ordered FP32 point signs. Adapted from 3F.1."""
from functools import lru_cache
from math import isqrt
from .io import need

ONE=1<<149
LARGEST=((1<<24)-1)<<253


def round_unit(a,b=1):
    if not a:return 0
    if a<0:return -round_unit(-a,b)
    need(b>0 and a<=LARGEST*b,"range")
    step=max(0,(a//b).bit_length()-24)
    q,r=divmod(a,b<<step)
    q+=int((r<<1)>(b<<step) or ((r<<1)==(b<<step) and q%2==1))
    return q<<step


@lru_cache(None)
def root(d):
    exact=d*ONE**2
    floor=isqrt(exact)
    step=max(0,floor.bit_length()-24)
    n=floor>>step
    cut=((2*n+1)<<step)**2
    return (n+int(4*exact>cut or (4*exact==cut and n%2)))<<step


@lru_cache(8192)
def exp_minus(z):
    need(z>=0,"sign of exponential")
    if not z:return ONE
    if z>=128*ONE:return 0
    for precision,steps in [(270,40),(500,80),(1000,130)]:
        scale=1<<precision
        # exp(-z/2^149) = exp(-y)^1024, 0<y<1/8.
        den=ONE<<10
        low=upper=L=U=scale
        for j in range(1,steps+1):
            L,U=z*L//(j*den),-(-z*U//(j*den))
            if j%2:low,upper=low-U,upper-L
            else:low,upper=low+L,upper+U
        low+=-z*U//((steps+1)*den)
        need(0<low<=upper,"series")
        for _ in range(10):
            low=low*low//scale
            upper=-(-upper*upper//scale)
        y=round_unit(low*ONE,scale)
        if y==round_unit(upper*ONE,scale):return y
    raise ArithmeticError("rounding not resolved")


def dot(u,v):
    s=0
    for x,y in zip(u,v,strict=True):
        s=round_unit(s+round_unit(x*y,ONE))
    return s


def mat(x,rows):
    return [dot(x,y) for y in zip(*rows,strict=True)]


def plus(x,y):
    return [round_unit(a+b) for a,b in zip(x,y,strict=True)]


def evaluate(data,query):
    d=len(data["Q"])
    @lru_cache(None)
    def col(i,t):
        r=plus(data["E"][t],data["P"][i])
        return r,mat(r,data["K"]),mat(r,data["V"])
    @lru_cache(None)
    def qhead(t):
        return mat(col(len(data["P"])-1,t)[0],data["Q"])
    def compute(x):
        parts=[col(i,t) for i,t in enumerate(x)]
        q=qhead(x[-1])
        scores=[round_unit(dot(q,p[1])*ONE,root(d)) for p in parts]
        h=[exp_minus(round_unit(max(scores)-z)) for z in scores]
        total=0
        for a in h:total=round_unit(total+a)
        p=[round_unit(a*ONE,total) for a in h]
        y=plus(parts[-1][0],mat(mat(p,[a[2] for a in parts]),data["O"]))
        return mat(y,data["U"])
    return [compute(x) for x in query]
