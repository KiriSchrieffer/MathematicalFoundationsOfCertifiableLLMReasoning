"""Independent interval checks via a positive exponential series and reciprocal.

Do not import the production exponent bracket. Do not use host floating
exponentials. Each divided power is accumulated outward as Python integers.
"""
from collections import Counter
import ctypes as ct
from functools import lru_cache
from random import Random

import numpy as np

from ...fast import engine as e
from .geometry import check


H=1<<352
Q=1<<44
U=1<<24
ETA=H>>150


def ceil(p,q):
    return -((-p)//q)


@lru_cache(maxsize=12000)
def positive_reciprocal(a,p):
    if a==0:
        return H,H
    den=1<<(p+9)
    check(0<2*a<=den,"scaled precision")
    low=high=s=t=H
    for j in range(1,63):
        s=(s*a)//(j*den)
        t=ceil(t*a,j*den)
        low+=s
        high+=t
    # The 63rd term and everything after are at most two such terms.
    high+=2*ceil(t*a,63*den)
    lo=H*H//high
    hi=ceil(H*H,low)
    for _ in range(9):
        lo=lo*lo//H
        hi=ceil(hi*hi,H)
    return lo,hi


def scaled(a,p):
    while p and not a&1:
        a>>=1
        p-=1
    return positive_reciprocal(a,p)


def check_bound(a,p,lo,hi):
    check(0<=lo<=hi<=Q,"nonpositive or reversed weight")
    if not a:
        check((lo,hi)==(Q,Q),"zero gap")
        return
    if a>=64<<p:
        check((lo,hi)==(0,1),"large score gap")
        return
    l,r=scaled(a,p)
    den=U<<p
    # Check the unrelaxed S1 ideal enclosure, not merely the rounded e.
    check(lo==0 or (lo*H+Q*ETA)*U*den <= Q*l*(U-1)*(den-a),
          ("low bound",a,p,lo,hi))
    check(hi==Q or (hi*H-Q*ETA)*U*(den-a) >= Q*r*(U+1)*den,
          ("high bound",a,p,lo,hi))


def run(lib):
    counter=Counter()
    for j,(l,r,p) in enumerate(lib.grid.tolist()):
        lo,hi=scaled(j,5)
        check(l*H<=lo<<p and hi<<p<=r*H,("wrong grid interval",j,l,r,p))
        counter["grid_entries"]+=1
    arg = lambda d: np.ctypeslib.ndpointer(dtype=d,flags="C_CONTIGUOUS")
    proc=lib.weight_batch
    proc.argtypes=[ct.c_int,arg(np.uint64),arg(np.uint64),ct.c_int,arg(np.int64)]
    proc.restype=ct.c_int
    rng=Random(103373)
    for p in range(5,59):
        last=(1<<63)-2
        knots = {0,1,last,last-1}
        for j in range(2049):
            center=j<<(p-5)
            for a in (center-1,center,center+1):
                if 0<=a<=last:
                    knots.add(a)
        for _ in range(71):
            knots.add(rng.randint(0,min(last,64<<p)))
        gaps=np.array(sorted(knots),np.uint64)
        output=np.empty((len(gaps),2),np.int64)
        check(proc(p,lib.grid,gaps,len(gaps),output)==0,"unsupported weight table")
        for a,(l,r) in zip(gaps.tolist(),output.tolist(),strict=True):
            check_bound(a,p,l,r)
            counter["gaps"]+=1
            counter["shortcuts"]+=int(a>=64<<p)
            counter["clamped_low"]+=int(not l)
            counter["clamped_high"]+=int(r==Q)
        counter["precision_levels"]+=1
    for invalid in (0,4,59,64):
        check(proc(invalid,lib.grid,gaps,len(gaps),output)!=0,"bad exponent scale")
        counter["invalid_scales"]+=1
    return dict(counter)


if __name__=="__main__":
    with e.build() as lib:
        print(run(lib))
