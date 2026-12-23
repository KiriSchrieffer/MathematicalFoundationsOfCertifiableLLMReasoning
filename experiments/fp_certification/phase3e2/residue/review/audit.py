"""Blind synthetic validation of exact dot-error merging and refinements."""
from .runtime import I,MAX,HERE,ref,need,hashes,record
from . import refined
from .. import dot
from itertools import product
from collections import Counter
from fractions import Fraction as F
from argparse import ArgumentParser
from random import Random
from math import prod
from pathlib import Path


def brute(inputs,columns,signs):
    minimum=maximum=None
    count=0
    for x in product(*inputs):
        error=0
        for col,direction in zip(columns,signs,strict=True):
            computed=ref.dot(x,col)
            exact=sum(t*w for t,w in zip(x,col,strict=True))
            error+=direction*(I*computed-exact)
        minimum=error if minimum is None else min(minimum,error)
        maximum=error if maximum is None else max(maximum,error)
        count+=1
    return (minimum,maximum),count


def run_case(inputs,columns,stats,signs=None):
    if signs is None:
        signs=(1,-1)[:len(columns)]
        prior,data=dot.solve(inputs,columns)
    else:
        data=None
    result,log=refined.solve(inputs,columns,signs=signs)
    baseline,n=brute(inputs,columns,signs)
    need(result==baseline,"refined extrema do not match enumeration")
    stats["cells"]+=1
    stats["point_visits"]+=n
    stats["dimension_sum"]+=len(inputs)
    if data is not None:
        need(prior==baseline,"old extrema do not match enumeration")
        need(all(a<=b for a,b in zip(log["states"],data["states"],strict=True)),"state increase")
        need(log["transitions"]<=data["transitions"],"transition increase")
        stats["old_work"]+=data["transitions"]
        stats["new_work"]+=log["transitions"]
        stats["before_symbol_compression"]+=log["before_symbol_fold"]
        stats["strict_work_savings"]+=int(data["transitions"]>log["transitions"])
        stats["strict_bucket_savings"]+=int(data["states"]!=log["states"])
    return result


def one_sign(x):
    return -1 if x<0 else 1


def defects():
    # Smallest ordinary integer landmark with nonunit spacing is 2^24.
    z=1<<24
    wrong=[]
    for name,row,columns,oldkey in (
        ("missing_factor_two",[[z,z+2],[1]],[[I,I]],lambda a:a[0]%2),
        ("crossing_binade",[[z-4,z],[1]],[[I,I]],lambda a:a[0]%4),
        ("prefix_difference_only",[[z,z+2],[1]],[[I,I],[I,0]],lambda a:a[0]-a[1]),
        ("dropping_signed_ideal",[[0,1],[1]],[[I//4,0]],lambda a:a[0])):
        sig=(1,-1)[:len(columns)]
        honest=run_case(row,columns,Counter())
        first=[tuple(ref.rn(t*w[0],I) for w in columns) for t in row[0]]
        need(oldkey(first[0])==oldkey(first[1]),"counterexample must collide")
        # The first three cases have zero prefix cost; silently reusing the
        # first prefix state would assign its local increment to both.
        prices=[brute([[t],[1]],columns,sig)[0][0] for t in row[0]]
        need(min(prices)==honest[0]<honest[1]==max(prices),"missing endpoint")
        if name!="dropping_signed_ideal":
            need(all(sum(s*(x*I-t*w[0]) for s,x,w in zip(sig,a,columns))==0
                     for a,t in zip(first,row[0])),"initial expense")
        wrong.append(dict(case=name,inputs=row,weights=columns,states=first,
                 projected_key=oldkey(first[0]),raw_errors=prices,correct=list(honest)))
    domain=[[1,3],[1,3]]
    weights=[[I//2,I//2]]
    all_values=run_case(domain,weights,Counter())
    linked=[brute([[a],[b]],weights,(1,))[0][0] for a,b in ((1,3),(3,1))]
    need(all_values==(-I,I) and linked==[0,0],"language example")
    return dict(collisions=wrong,cartesian=all_values,restricted=linked)


def family():
    u=I>>24
    data=[]
    for n in (2,5,9,12,14,15,19,23):
        inputs=[[0,(1<<i)*u] for i in range(n)]+[[I,-I-(1<<n)*u]]
        weights=[[I]*(n+1)]
        true,info=refined.solve(inputs,weights)
        need(true==(-I*u,I*u),"conditional family extrema")
        need(max(info["states"])==4 and info["transitions"]==8*n-2,"linear transitions")
        if n<=14:
            old,measure=dot.solve(inputs,weights)
            need(old==true and max(measure["states"])==1<<n and
                 measure["transitions"]==4*(1<<n)-2,"nominal work")
            status="complete"
        else:
            try:
                dot.solve(inputs,weights)
            except dot.CapacityError:
                status="old_cap"
            else:
                raise ArithmeticError("expected old cap")
        if n<=12:
            expected,mass=brute(inputs,weights,(1,))
            need(true==expected,"family brute")
        data.append(dict(n=n,original_peak=1<<n,original_full_work=4*(1<<n)-2,
              status=status,reduced_peak=max(info["states"]),reduced_work=info["transitions"],
              true_errors=tuple(str(F(z,I*I)) for z in true)))
    x=[list(range(32)) for _ in range(8)]
    columns=[[I//128]*8]
    before,book=dot.solve(x,columns)
    after,details=refined.solve(x,columns)
    need(before==after==(-8*31*(I//128),0),"ideal terms in a common bucket")
    return dict(symbol_conditioning=data,fold=dict(original=book["transitions"],
                refined=details["transitions"],values=after,witness_low=details["minimum_witness"],
                witness_high=details["maximum_witness"]))


def random_grid(n=720):
    rng=Random(1820)
    totals=[Counter(),Counter(),Counter()]
    def value():
        return rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(0,190)
    def coefficient():
        return rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(0,139)
    for rep in range(n):
        size=1+rep%6
        inputs=[]
        for i in range(size):
            points=[]
            for _ in range(rng.randrange(1,5)):
                if rep%5==0:
                    y=rng.randint(-14,14)
                elif rep%5==1:
                    y=rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(121,127)
                elif rep%5==2:
                    e=rng.randrange(24,200)
                    y=ref.rn(rng.choice((-1,1))*(1<<e)+rng.randrange(-5,6)*(1<<(e-24)))
                else:y=value()
                points.append(y)
            inputs.append(sorted(set(points)))
        columns=[]
        for j in range(3):
            weights=[]
            for i in range(size):
                if rep%4==0:
                    w=rng.randint(-8,8)*(I//8)
                elif rep%4==1:
                    w=rng.choice((0,I,I//2,-I,1,-1))
                elif rep%4==2 and j and i+1<size:
                    w=columns[0][i]
                else:w=coefficient()
                weights.append(w)
            columns.append(weights)
        for count in (1,2):
            run_case(inputs,columns[:count],totals[count-1])
        if rep%3==0:
            run_case(inputs,columns,totals[2],(3,-2,1))
    return dict(one=totals[0],pair=totals[1],triple=totals[2])


def thresholds():
    """All binary32 stride transitions, both signs and near-carry patterns."""
    c=Counter()
    for g in range(254):
        z=1<<(23+g)
        d=1<<g
        for sign in (-1,1):
            Y=[sorted({ref.rn(sign*z+v*d) for v in (-2,-1,0,1,2)}),
               [-d,d],[-d,0,d]]
            weights=[[I,I,I],[I,0,-I]]
            run_case(Y,weights,c)
    for y in ([[MAX],[0]],[[MAX],[-MAX]], [[-MAX],[MAX]], [[1,-1],[0]]):
        run_case(y,[[I,I]],c)
    failures=0
    s=1<<24
    for fn in (lambda:dot.solve([[MAX],[1]],[[I,I]]),
               lambda:dot.solve([[s,s+2],[1]],[[I,I]],cap=1),
               lambda:dot.solve([[s,s+2],[1]],[[I,I]],ops=3),
               lambda:refined.solve([[s+1]],[[I]]),
               lambda:refined.solve([[MAX]],[[2*I]]),
               lambda:refined.solve([[s,s+2],[1]],[[I,I]],limit=1)):
        try:fn()
        except (ArithmeticError,ValueError):
            failures+=1
            continue
        raise ArithmeticError("invalid or exhausted case accepted")
    return dict(counters=c,rejections=failures)


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    opt=parser.parse_args()
    files=(Path(__file__),refined,dot,dot.fp,Path(dot.__file__).parents[1]/"numerics"/"signed.py")
    source=hashes(*files)
    result=dict(sources=source,defects=defects(),random=random_grid(),powers=thresholds(),family=family())
    need(source==hashes(*files),"source changed")
    record("audit.json",result,opt.write)
    print(result["random"],result["powers"])


if __name__=="__main__":
    main()
