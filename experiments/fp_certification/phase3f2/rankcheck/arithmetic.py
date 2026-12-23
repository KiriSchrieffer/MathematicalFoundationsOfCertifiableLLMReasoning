"""Reconstruct signed S1 with Python integers and exact dyadic rationals.

No import from the old coefficient, interval or integer kernels. All scaling
of U, O, V and r is inferred independently from the actual denominators.
"""
from functools import lru_cache
from fractions import Fraction as R
from math import ceil
from .io import need,require
import numpy as np

Q=1<<44
unit=R(1,1<<24)
tiny=R(1,1<<150)
A=1+unit
F=1<<62


def packed(arr):
    pairs=[float(x).as_integer_ratio() for x in arr.ravel()]
    scale=max(b for a,b in pairs)
    return np.array([int(a)*(scale//int(b)) for a,b in pairs],dtype=object).reshape(arr.shape),scale


def common(seq):
    den=max(x.denominator for x in seq)
    need(all(den%x.denominator==0 for x in seq),"dyadic")
    return np.array([x.numerator*(den//x.denominator) for x in seq],dtype=object),den


def exp32():
    # Alternating series bracket for exp(-1/32). 32 terms already give
    # more than 260 bits. Between grid points enclose by directed recurrence.
    p=R(1)
    term=R(1)
    for j in range(1,35):
        term=-term/(32*j)
        p+=term
    return p-term,p


@lru_cache(maxsize=1)
def grid():
    base_lo,base_hi=exp32()
    S=1<<300
    L=base_lo.numerator*S//base_lo.denominator
    H=ceil(base_hi*S)
    low=high=S
    result=[]
    for _ in range(2048):
        shift=low.bit_length()-62
        need(high.bit_length()==low.bit_length() and shift>0,"normalization")
        x=low>>shift
        y=-(-high>>shift)
        need(x<=y<=x+1 and (x<<shift)<=low<=high<=(y<<shift),"exponential table")
        result.append((x,y,1<<(300-shift)))
        low=low*L//S
        high=-(-high*H//S)
    return result


@lru_cache(maxsize=100000)
def enclosure(numer,denom):
    if numer==0:return Q,Q
    need(numer>0,"score reference")
    if numer>=denom*64:return 0,1
    j,rem=divmod(32*numer,denom)
    require((F*rem)%(32*denom)==0,"unequal integer representation")
    gL,gU,div=grid()[j]
    y=F*rem//(32*denom)
    a,b=0,F
    for h in reversed(range(1,11)):
        a,b=F+(-y*b//(h*F)),F-(y*a//(h*F))
    lo=Q*a*gL//(F*div)
    hi=-(-Q*b*gU//(F*div))
    error=-(-numer*(Q//(1<<24))//denom)
    lo=(lo*(Q-error)//Q)*(Q-(Q>>24))//Q-1
    hi=-(-hi*(Q+(Q>>24))//(Q-error))+1
    return max(0,lo),min(Q,hi)


def boxes(front,m):
    k,v,q=front.k,front.v,front.q
    codes,den=packed(front.s)
    top=max(max(codes[:-1,:m+1].flat),codes[-1,q])
    bounds=np.zeros((k,v,2),dtype=object)
    for i in range(k):
        for t in (range(m+1) if i<k-1 else (q,)):
            bounds[i,t]=enclosure(top-codes[i,t],den)
    return bounds


class Exact:
    def __init__(self,front):
        k,d=front.k,front.d
        self.f=front
        r,dr=packed(front.r)
        V,dv=packed(front.V)
        O,do=packed(front.W["O"])
        U,du=packed(front.W["U"])
        self.U,self.du=U,du
        self.r,self.dr=r,dr
        self.VO,self.Z=V@O,abs(V)@abs(O)
        self.den=dv*do*du
        gamma=A**d-1
        kappa=A**(k+d+2)-1
        tau=d*A**(d-1)*tiny
        # Form B_y and gamma(|r|+B_y) directly from the graph, no pre-divided recipes.
        residual=[R(abs(x),dr) for x in r]
        H=[R(h,dv) for h in abs(V).max(axis=1).sum(axis=0)]
        Bz=[tiny*(A**k*h+k*A**(k-1)) for h in H]
        By=[A*(tau+A**d*sum(z*abs(o) for z,o in zip(Bz,col,strict=True))/do)+unit*x
            for x,col in zip(residual,O.T,strict=True)]
        gy=[gamma*(a+b) for a,b in zip(By,residual,strict=True)]
        self.C,self.cden=common(By+gy+[2*tau])
        self.E,self.eden=common([kappa,gamma*(1+kappa)])

    def coefficients(self,m):
        d=self.f.d
        U=self.U
        delta=U[:,[m]]-U
        total=abs(U[:,[m]])+abs(U)
        a=Q*(self.r@delta)
        b=Q*(self.VO[:,:m+1]@delta)
        by=self.C
        c=by[:d]@abs(delta)+by[d:-1]@total+by[-1]*self.du
        c=-((-c*Q)//(self.cden*self.du))
        z=self.Z[:,:m+1]
        e=self.E[0]*(z@abs(delta))+self.E[1]*(z@total)
        e=-((-e*Q)//(self.eden*self.den))
        need(c.min()>=0 and e.min()>=0,"loss")
        return a,b,c,e

    def prices(self,m):
        f=self.f
        k,v=f.k,f.v
        weights=boxes(f,m)
        a,b,c,e=self.coefficients(m)
        result=np.zeros((k,v,2,v),np.int64)
        for i in range(k):
            p=k-max(1,i)
            f0=(1-unit)**p*Q
            I=f0.numerator//f0.denominator,ceil(A**p*Q)
            for index,direction in enumerate((1,-1)):
                alpha=direction*a//(self.dr*self.du)-c
                low=np.minimum(alpha*I[0],alpha*I[1])//Q
                g=low+direction*b[i]//self.den-e[i]
                lo,hi=weights[i,:m+1].T
                cost=np.minimum(lo[:,None]*g,hi[:,None]*g)//Q
                cost[:,m]=0
                need(max(cost.max(),-cost.min())*k<1<<61,"S1 bounded sum")
                result[i,:m+1,index]=cost
        return result
