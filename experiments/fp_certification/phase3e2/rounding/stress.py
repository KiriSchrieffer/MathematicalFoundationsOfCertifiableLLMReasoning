"""Differential checks against exhaustive IEEE grid rounding, direct logits, and old kernels."""
from functools import lru_cache
from itertools import product
from fractions import Fraction
from random import Random
from collections import Counter
from hashlib import sha256
from math import prod
from pathlib import Path
import argparse
import json
import psutil
from .grid import AP,maximum_tie,strict,minimum_gap
from .transfer import bound,minimum
from ..numerics import terminal,numeric,prefix
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2 import half

HERE=Path(__file__).resolve().parent
I=fp.ONE


def answers(one,two,scale):
    ans=[]
    for a in range(one.lo,one.hi+1,one.step):
        for b in range(two.lo,two.hi+1,two.step):
            ans.append((a-b,fp.rn(a,scale)-fp.rn(b,scale),a,b))
    return ans


def compare(one,two,scale,rng):
    decisions=answers(one,two,scale)
    if scale==1:
        closest=maximum_tie(one,two)
        ref=max((d for d,z,a,b in decisions if z==0),default=None)
        require(closest[0]==ref,("tie cap",one,two,closest,ref))
        if ref is not None:
            _,a,b,y,count=closest
            require(a-b==ref and fp.rn(a)==fp.rn(b) and (ref,0,a,b) in decisions,"invalid equality")
    points={one.lo-two.hi-2,one.hi-two.lo}
    for _ in range(4):
        x=rng.choice(decisions)[0]
        points.update((x-1,x))
    for d in points:
        feasible=[entry for entry in decisions if entry[0]>=d]
        expected=min(t[1] for t in feasible)
        achieved,a,b,n=minimum(one,two,d,scale)
        require((a-b,achieved,a,b) in feasible and achieved==expected,
                ("RN gap",one,two,d,scale,achieved,expected))
        require(minimum_gap(d,one,two)==min(t[0] for t in feasible),"unrounded minimum")
        if scale==1:require(strict(d,one,two)["proves"]==(expected>0),"tie criterion")
    return len(decisions),len(points)


def sampling(rng):
    count=Counter()
    # Positive, negative, subnormal, binade carries, zero crossings, sparse lattices.
    for scale in (1,I):
        for exp in range(0,277,3):
            for sign in (-1,1):
                for _ in range(12):
                    base=sign*(1<<exp)*scale
                    jump=scale<<max(0,exp-23)
                    def lattice():
                        step=1<<rng.randrange(max(0,jump.bit_length()-5),jump.bit_length()+5)
                        lower=base+rng.randint(-12*jump,12*jump)
                        high=lower+rng.randint(0,6)*step
                        if max(abs(lower),abs(high))>fp.MAX*scale:return AP(0,0,step)
                        return AP(lower,high,step)
                    p,q=lattice(),lattice()
                    n,t=compare(p,q,scale,rng)
                    count["lattices"]+=1
                    count["pairs"]+=n
                    count["conditions"]+=t
        for _ in range(1200):
            exp=rng.randrange(0,277)
            step=1<<max(0,exp-4+(149 if scale==I else 0))
            axes=[]
            for __ in (1,2):
                stride=step<<rng.randrange(3)
                trigger=rng.randint(-5*stride,2*stride)
                end=trigger+rng.randrange(8)*stride
                if max(abs(trigger),abs(end))>=fp.MAX*scale:trigger=end=0
                axes.append(AP(trigger,end,stride))
            n,t=compare(*axes,scale,rng)
            count["lattices"]+=1
            count["pairs"]+=n
            count["conditions"]+=t
        # Dense points around powers of two, tested over integer cells.
        for g in (0,1,2,3,4):
            point=(1<<(23+g))*scale
            for a,b in product((-6,0,4),(-8,-3,3)):
                one=AP(point+a,point+a+9,1)
                two=AP(point+b,point+b+12,2)
                n,t=compare(one,two,scale,rng)
                count["lattices"]+=1
                count["pairs"]+=n
                count["conditions"]+=t
    return dict(count)


def readout(rng):
    count=Counter()
    for n in (2,3,4,8,32):
        for r in range(130):
            choices=[]
            m=[]
            j=[]
            for i in range(n):
                exponent=rng.choice((85,118,146,152))
                value=fp.rn(rng.randint(-24,24)*(1<<exponent))
                if i<=2:
                    block=[value,fp.rn(value+rng.randrange(1,6)*(1<<max(0,abs(value).bit_length()-24)))]
                    if r%5==0:block.append(-value)
                else:block=[value]
                choices.append(sorted(set(block)))
                m.append(rng.randint(-16,16)*(I>>4))
                j.append(m[-1] if r%3 and i<n-1 else rng.randint(-16,16)*(I>>4))
            endpoints=[(min(a),max(a)) for a in choices]
            old1=prefix.column(endpoints,m)
            old2=prefix.column(endpoints,j)
            old=prefix.compare(endpoints,m,j,old1,old2)
            reference=max(old[k] for k in ("prefix","box","lattice"))
            endpoint=prefix.endpoint_gap(old1,old2)
            g=bound(endpoints,m,j)["gap"]
            require(g*I>=max(endpoint,reference),("does not dominate prefix",n,r,old,g))
            count["groups"]+=1
            count["better_prefix"]+=int(g*I>reference)
            count["better_both"]+=int(g*I>max(reference,endpoint))
            for x in product(*choices):
                delta=fp.dot(x,m)-fp.dot(x,j)
                require(delta>=g,"invalid true-value comparison")
                count["points"]+=1
    return dict(count)


def model(n=2,salt=3):
    # n distinct low tokens, one maximum q=n. All numbers are dyadic.
    require(2<=n<=128 and salt in (3,4,5,6),"test family")
    w=dict(E=[[(128+v)*I//64,0] for v in range(n)]+[[0,I]],P=[[0,0],[0,0]],
           Q=[[0,0],[0,0]],K=[[0,0],[0,0]],V=[[I,0],[0,0]],O=[[I,0],[0,0]],
           U=[[I]*(n+1),[0]*n+[salt*(I>>25)]])
    if n==2:w["E"][:2]=[[5*I//2,0],[7*I//2,0]]
    return w


def examples():
    details=[]
    for n in (2,3,9,64,128):
        w=model(n)
        obj=half.Bound(w)
        axes=[list(range(n)),[n]]
        y=obj.envelope(axes)["y"]
        direct=terminal.decide(w,(obj.r,obj.s,obj.v),axes,[0])
        delta=[fp.forward(w,(a,n)) for a in axes[0]]
        unit=I>>23
        require(all(r[n]-max(r[:-1])==unit for r in delta),"toy truth")
        H=obj.prove(axes,[0])[0]["weighted"]
        N=numeric.Numeric(w,bound=obj).prove(axes,[0])[0]["weighted"]
        def run(**kw):return bound(y,obj.U[n],obj.U[0],**kw)["gap"]
        ref=run()
        require(ref==unit and direct is None and H<0 and N<0,"separation")
        points={key:str(Fraction(run(**{key:False}),unit)) for key in ("addition","product","lattice","common","final")}
        details.append(dict(n=n,H=H,N=N,cell=direct,gap=str(Fraction(ref,I)),omit=points))
    return details


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    arg=p.parse_args()
    psutil.Process().cpu_affinity([16])
    rng=Random(2026122223)
    out=dict(examples=examples(),lattice=sampling(rng),readout=readout(rng))
    out["sha"]={f.name:sha256(f.read_bytes()).hexdigest() for f in (HERE/f for f in ("stress.py","grid.py","transfer.py"))}
    data=json.dumps(out,sort_keys=True).encode()
    print(out["lattice"],out["readout"],out["examples"][0])
    dest=HERE/"stress.json"
    if arg.save:
        with dest.open("xb") as z:z.write(data)
    else:require(dest.read_bytes()==data,"different answers")
