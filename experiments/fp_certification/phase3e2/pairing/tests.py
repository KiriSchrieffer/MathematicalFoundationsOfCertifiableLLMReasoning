"""Exact small occupancy domains, threshold recurrence and transcript tampering."""
from itertools import product,combinations
from fractions import Fraction
from math import prod
from hashlib import sha256
from collections import Counter
from functools import lru_cache
from pathlib import Path
import psutil,sys
from . import policy,check
from ..information.audit import game
from ..information.replay import charge
from ..trial.config import wire,write,require


def relation(a,b):
    for i in range(1,1<<(a*b)):
        terms=[]
        masks=[]
        for x in range(a):
            bad=(i>>(x*b))&((1<<b)-1)
            masks.append(bad)
            if bad:terms.append((x,tuple(0 if q==x else 30 for q in range(a)),
                       tuple(0 if bad>>y&1 else 30 for y in range(b))))
        yield terms,tuple(masks)


def test():
    psutil.Process().cpu_affinity([14])
    totals=Counter()
    digest=sha256()
    for shape in ((2,2),(2,3),(3,2),(2,4),(3,3),(2,5),(5,2),(2,6)):
        for row,mask in relation(*shape):
            for name in ("Paired","Largest"):
                rec,raw,curve=policy.run([row],shape,name)
                check.ordered(shape,[row],name,rec,raw)
                require((curve==charge(shape,[mask],raw)).all(),"profile")
                s=sum(x.bit_count() for x in mask)
                totals["positive_guarantees"]+=check.guarantees(1,s,curve,shape,name)
                totals["instances"]+=1
                digest.update(raw)
                if totals["instances"]<=360:
                    wrong=bytearray(raw)
                    wrong[4]^=1
                    try:check.ordered(shape,[row],name,rec,wrong)
                    except (ArithmeticError,RuntimeError,ValueError,AssertionError):totals["rejected"]+=1
                    else:raise RuntimeError("altered policy")
    for shape in ((2,),(5,),(8,),(13,),(2,3),(3,3),(2,4),(2,2,2)):
        for r in range(1,min(3,12//prod(shape))+1):
            domain=r*prod(shape)
            for L in range(2,6):
                for s in range(r,domain+1):
                    value=Fraction(0)
                    c=L-1
                    for b in range(domain-r+1):
                        e=b+r-s
                        if e>0:
                            value+=max(c*(1-value),Fraction(c,L))/(s+c)
                        gain=domain-game((shape,)*r,L,b,s)
                        require(gain<=domain*value,"growth upper")
                        digest.update(wire([shape,L,r,s,b,gain,str(value)]))
                        totals["growth"]+=1
    return dict(totals=dict(totals),digest=digest.hexdigest())


if __name__=="__main__":
    f=Path(__file__).with_name("tests.json")
    receipt=test()
    if "--save" in sys.argv:write(f,wire(receipt))
    else:require(f.read_bytes()==wire(receipt),"changed verification")
    print(receipt)
