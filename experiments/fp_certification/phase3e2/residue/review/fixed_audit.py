"""All-pair small-domain comparisons, long intervals, and rejection probes."""
from .runtime import I,HERE,ref,need,hashes,record
from . import fixed
from .. import suffix,check
from collections import Counter
from copy import deepcopy
from pathlib import Path
from itertools import product
from random import Random
from argparse import ArgumentParser

AP=suffix.AP
rng=Random(83011)


def points(APt):
    return range(APt[0],APt[1]+1,APt[2])


def step(x,terms):
    for c in terms:
        x=ref.rn(x+c)
    return x


def inspect(a,b,d,left,right,stats,brute):
    # Independent optimization over monotone itinerary changes first.
    val,x,y,count=fixed.minimum(a,b,d,left,right)
    doc=suffix.search(AP(*a),AP(*b),d,left,right)
    need(check.verify(AP(*a),AP(*b),d,left,right,doc),"rejected certificate")
    need(doc["value"]==val and x-y>=d and step(x,left)-step(y,right)==val,"oracle minimum")
    if brute:
        first={x:step(x,left) for x in points(a)}
        second={x:step(x,right) for x in points(b)}
        true=min(z-v for x,z in first.items() for y,v in second.items() if x-y>=d)
        need(true==val,"explicit minimum")
        stats["feasible_pairs"]+=sum(1 for x in first for y in second if x-y>=d)
        stats["all_pairs"]+=len(first)*len(second)
    stats["cases"]+=1
    stats["strict"]+=int(val>0)
    stats["raw_nonpositive"]+=int(d<=0)
    stats["swapped"]+=int(doc["opposite"])
    stats["blocks"]+=len(doc["blocks"])
    stats["three_final"]+=sum(len(v)==3 for lo,v in doc["blocks"])
    stats["three_coarse"]+=sum(len(r["steps"])==3 for r in count["regions"])
    stats["covered_by_repetition"]+=sum(1 for lo,segments in doc["blocks"] if segments[-1]<lo)
    stats["max_blocks"]=max(stats["max_blocks"],len(doc["blocks"]))
    stats["largest_left_suffix"]=max(stats["largest_left_suffix"],len(left))
    return doc


def tiny():
    stats=Counter()
    for c in (0,1<<24,-(1<<24),1<<27,-(1<<27)):
        strides=(1,2,4,8)
        origin=c-3
        end=c+3
        lattices=[(i,j,s) for i in range(origin,end+1) for s in strides for j in range(i,end+1,s)]
        for a,b in product(lattices,repeat=2):
            left,right=rng.choice((([1],[0]),([1,2],[1]),([-1,1,2],[-1,0,-2,1]),
                                  ([3,0,-2],[-2,0,1])))
            m=a[0]-b[1]
            n=a[1]-b[0]
            for d in range(m-1,n+1):
                inspect(a,b,d,left,right,stats,True)
    return stats


def random_cases():
    stats=Counter()
    for exp in range(254):
        for orientation in (-1,1):
            power=orientation*(1<<(exp+23))
            unit=1<<exp
            def short():
                lo=power+rng.randrange(-10*unit,10*unit+1)
                stride=1<<rng.randrange(max(0,exp-3),exp+4)
                return lo,lo+rng.randrange(1,10)*stride,stride
            def adds():
                return [ref.rn(rng.randint(-24,24)*unit) for _ in range(1+exp%8)]
            a,b=short(),short()
            for d in {a[0]-b[1]-1,rng.randint(a[0]-b[1],a[1]-b[0]),a[1]-b[0]}:
                inspect(a,b,d,adds(),adds(),stats,True)
    for i in range(620):
        p=1<<rng.randrange(0,228)
        s=p<<rng.randrange(5)
        t=p<<rng.randrange(5)
        a=(-5*s,6*s,s)
        b=(-7*t,4*t,t)
        def terms():
            return [ref.rn(rng.randrange(-12,13)*p*(1<<rng.randrange(0,29)))
                    for k in range(rng.randrange(1,11))]
        inspect(a,b,rng.randint(a[0]-b[1],a[1]-b[0]),terms(),terms(),stats,True)
    return stats


def wide():
    stats=Counter()
    for i in range(25):
        e=rng.randrange(60,245)
        a=(-(1<<e),1<<e,1<<rng.randrange(max(0,e-30),e-10))
        b=(-(1<<e),1<<e,1<<rng.randrange(max(0,e-26),e-7))
        def values():
            return [ref.rn(rng.randrange(-12,12)*(1<<(e-rng.randrange(7,34))))
                    for _ in range(1+i%5)]
        inspect(a,b,rng.randrange(-1<<e,1<<e),values(),values(),stats,False)
    for x in (1<<61,1<<159):
        inspect((-x,x,1),(-x,x,1),0,[0,1,2],[1,-2],stats,False)
    return stats


def edge_cases():
    z=1<<24
    a=(z-4,z-1,1)
    b=(z-4,z,1)
    stats=Counter()
    doc=inspect(a,b,0,[4],[0],stats,True)
    need(max(len(row[1]) for row in doc["blocks"])==3,"need three output plateaus")
    costs=[step(x,[4])-x for x in points(a)]
    need(costs==[4,3,4,5] and doc["value"]==3,"interior")
    # The same, nonnegative input relation allows phase-sensitive negative endpoints.
    cases=[(a,b,0,[4],[0]),((0,8,8),(2,3,1),0,[1,0],[0,1]),
           ((-8,8,1),(-16,16,4),-8,[2,-1],[-7,3,0])]
    for A,B,d,u,v in cases:
        inspect(A,B,d,u,v,stats,True)
    first,last=AP(*a),AP(*b)
    attempts=[]
    for k,value in (("value",4),("value",2),("x",False),("y",z),("opposite",True),
                    ("blocks",[]),("custom",[]),("blocks",[[z-1,[z-1]]])):
        p=deepcopy(doc)
        p[k]=value
        attempts.append(p)
    # A short coverage claim that falsely repeats after only half the true period.
    attempts.append(dict(doc,blocks=[[z-1,[z-3]]]))
    for bad in attempts:
        try:check.verify(first,last,0,[4],[0],bad)
        except (ValueError,ArithmeticError):continue
        raise ArithmeticError("forged receipt accepted")
    return dict(counterexample=doc,diagonal=costs,rejections=len(attempts))


def main():
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    files=(Path(__file__),fixed,suffix,check,suffix.fp,HERE.parents[1]/"rounding"/"grid.py")
    src=hashes(*files)
    result=dict(sources=src,edge_cases=edge_cases(),narrow=tiny(),random_grid=random_cases(),long=wide())
    need(src==hashes(*files),"source changed")
    record("fixed.json",result,args.write)
    print(result["narrow"],result["random_grid"],result["long"])


if __name__=="__main__":
    main()
