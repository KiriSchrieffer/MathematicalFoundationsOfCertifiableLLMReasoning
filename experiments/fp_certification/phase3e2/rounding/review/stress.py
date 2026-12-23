"""Independent plateau/trapezoid, frozen production and full small-AP comparisons."""
from .runtime import receipt,digest,HERE
from . import exact
from .. import grid,transfer
from .... import preflight as independent
from pathlib import Path
from itertools import product
from random import Random
from collections import Counter
from argparse import ArgumentParser


I=exact.I
MAX=exact.MAX


def expect(ok,*args):
    if not ok:
        raise ArithmeticError(args)


def xs(a):
    return range(a[0],a[1]+1,a[2])


def member(p,a):
    return a[0]<=p<=a[1] and (p-a[0])%a[2]==0


def evaluate(a,b,scale,counts,thresholds=None,brute=True):
    lhs,rhs=grid.AP(*a),grid.AP(*b)
    t=exact.maximum_tie(a,b,scale)
    tie=t[0] if t is not None else None
    counts["progression_pairs"]+=1
    counts["different_strides"]+=int(a[2]!=b[2])
    counts["tie_empty"]+=int(tie is None)
    counts["negative_max_tie"]+=int(tie is not None and tie<0)
    if scale==1:
        p=grid.maximum_tie(lhs,rhs)
        expect(p[0]==tie,"orbit disagreement",a,b,t,p)
        if tie is not None:
            expect(member(p[1],a) and member(p[2],b) and p[1]-p[2]==tie and
                   independent.rn(p[1])==independent.rn(p[2]),"invalid tie witness")
    if brute:
        xvals={x:independent.rn(x,scale) for x in xs(a)}
        yvals={x:independent.rn(x,scale) for x in xs(b)}
        pairs=sorted((x-y,s-t) for x,s in xvals.items() for y,t in yvals.items())
        expected=max((z for z,v in pairs if v==0),default=None)
        expect(expected==tie,"tie brute",scale,a,b,expected,t)
        counts["explicit_pairs"]+=len(pairs)
        if thresholds is None:
            thresholds={a[0]-b[1]-1}
            thresholds.update(g for g,v in pairs)
            thresholds.update(g+1 for g,v in pairs)
            thresholds.update((0,-1,1))
    for d in sorted(thresholds):
        if d>a[1]-b[0]:
            continue
        raw,x,y=exact.raw_lower(a,b,d)
        rounded,p,q=exact.minimum(a,b,d,scale)
        rs=grid.minimum_gap(d,lhs,rhs)
        v,j,k,used=transfer.minimum(lhs,rhs,d,scale)
        expect(raw==rs and rounded==v,"lower disagreement",a,b,d,scale,raw,rs,rounded,v)
        expect(member(j,a) and member(k,b) and j-k>=d and
               independent.rn(j,scale)-independent.rn(k,scale)==v,"bad lower witness")
        expect((raw>0 and (tie is None or raw>tie))==(v>0),"strict sign",a,b,d,raw,tie,v)
        if scale==1:
            decision=grid.strict(d,lhs,rhs)
            expect(decision["proves"]==(v>0) and decision["minimum"]==raw,
                   "production strict")
        if brute:
            expect(min(u for u,w in pairs if u>=d)==raw and
                   min(w for u,w in pairs if u>=d)==v,"direct selection",a,b,d,scale,v)
        counts["lower_cases"]+=1
        counts["strict"]+=int(v>0)
        counts["nonpositive_d"]+=int(d<=0)
        counts["nonpositive_d_strict"]+=int(d<=0 and v>0)
        counts["proper_class_holes"]+=int(rs>max(a[0]-b[1],grid.ceilclass(d,lhs,rhs)))
        counts["largest_point_visits"]=max(counts["largest_point_visits"],used)


def tiny(scale):
    stats=Counter()
    for shift,center,width in ((0,0,5),(1,1<<24,5),(3,(1<<26),5),
                              (4,-(1<<27),5),(253,MAX-(3<<253),5)):
        unit=max(1,(scale<<shift)//4)
        points=[center*scale+t*unit for t in range(-width//2,width//2+1)]
        progs=set()
        for i,t in enumerate(points):
            for jump in (1,2,4,8):
                for z in range(i,len(points),jump):
                    progs.add((t,points[z],unit*jump))
        for a,b in product(sorted(progs),repeat=2):
            evaluate(a,b,scale,stats)
    return stats


def powers(scale):
    stats=Counter()
    for exponent in range(254):
        power=scale<<(23+exponent)
        U=scale<<exponent
        for side in (-1,1):
            for k in (1,2,4,16):
                s=max(1,U//4)
                p=side*power
                a=(p-s*7,p+s*7,s)
                b=(p-s*9,p-s*9+3*k*s,k*s)
                thresholds=(-4*U,-U,-1,0,1,U//2,U,2*U,a[1]-b[0])
                evaluate(a,b,scale,stats,thresholds)
    return stats


def random_cases(scale,n):
    rng=Random(52170+scale)
    stats=Counter()
    for i in range(n):
        exponent=rng.randrange(254)
        U=scale<<exponent
        center=rng.choice((-1,1))*rng.randrange(1<<23,(1<<24)-1)*U
        def gen(offset):
            s=1<<rng.randrange(max(0,U.bit_length()-6),U.bit_length()+7)
            lo=max(-MAX*scale,min(MAX*scale,offset+rng.randint(-5*U,5*U)))
            count=rng.randrange(11)
            hi=lo+min(count,(MAX*scale-lo)//s)*s
            if lo==hi and rng.randrange(2):
                s=1<<600
            return lo,hi,s
        a,b=gen(center),gen(center if i%4 else -center)
        lo,hi=a[0]-b[1],a[1]-b[0]
        values=[lo-1,lo,rng.randint(lo,hi),hi,hi-1,0,1,-1]
        evaluate(a,b,scale,stats,values)
    return stats


def huge(scale):
    stats=Counter()
    M=MAX*scale
    y=scale*I
    cases=[(-M,M,1),(-M,0,scale),(0,M,scale),(-y,y,1),(-y,y,scale),
           (-M,M,1<<253),(M,M,1<<600),(0,0,1<<600)]
    for i,a in enumerate(cases):
        for j,b in enumerate(cases):
            lo=a[0]-b[1]
            hi=a[1]-b[0]
            ds={lo,hi,(lo+hi)//2,-1,0,1}
            evaluate(a,b,scale,stats,ds,False)
    return stats


def invalid():
    ops=[lambda:grid.AP(0,1,2),lambda:grid.AP(0,9,3),
         lambda:grid.AP(0,1,0),lambda:grid.AP(True,3,1),
         lambda:grid.AP(MAX*I+1,MAX*I+1,1)]
    a=grid.AP(0,8,8)
    b=grid.AP(2,3,1)
    high=grid.AP(MAX*I,MAX*I,1)
    ops.extend((lambda:grid.strict(7,a,b),lambda:grid.maximum_tie(high,high),
                lambda:transfer.minimum(a,b,7),lambda:transfer.minimum(a,b,0,8),
                lambda:transfer.minimum(high,high,0,1)))
    for func in ops:
        try:func()
        except (ValueError,ArithmeticError):continue
        raise ArithmeticError("invalid sample not rejected")
    expect(grid.strict(0,a,b)["minimum"]==5 and grid.strict(0,a,b)["proves"],"lattice hole")
    expect(transfer.minimum(high,high,0,I)[0]==0,"scaled max finite")
    return len(ops)


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    src=[Path(__file__),*(Path(m.__file__) for m in (grid,transfer,exact,independent)),HERE/"runtime.py"]
    files=digest(src)
    result=dict(invalid=invalid(),sources=files)
    for scale in (1,I):
        name="add" if scale==1 else "product"
        result[name]=dict(tiny=tiny(scale),powers=powers(scale),
                          random=random_cases(scale,1800),wide=huge(scale))
        print(name,result[name],flush=True)
    expect(digest(src)==files,"source changed")
    receipt("stress.json",result,args.write)


if __name__=="__main__":
    main()
