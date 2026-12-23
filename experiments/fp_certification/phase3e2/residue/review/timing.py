"""Auxiliary synthetic measurements confined to the review directory and one CPU.

The comparable core uses the same scalar implementation and transition code.
Separate public timings charge each version its own scheduling and witnesses.
No certificate, file, or data-set I/O takes place inside measurements.
"""
from .runtime import I,ref,HERE,need,hashes,record
from . import refined
from .. import dot
from random import Random
from statistics import median
from time import perf_counter_ns
from pathlib import Path
from math import prod
from argparse import ArgumentParser


def cases():
    for n in (5,9,12,14):
        u=I>>24
        before=[[0,u<<i] for i in range(n)]
        yield "conditional_"+str(n),before+[[I,-I-(u<<n)]],[[I]*(n+1)]
    # A constant suffix really crosses the grid boundary. Neither test can
    # declare this last layer stable from the enclosure used by the method.
    n=12
    u=I>>24
    yield "unstable",[[0,u<<i] for i in range(n)]+[[I-(u<<(n-1))]],[[I]*(n+1)]
    yield "all_unit_spacing",[[0,1<<i] for i in range(14)],[[I]*14]
    yield "same_rounded_symbol",[list(range(32)) for i in range(8)],[[I//128]*8]


def build(inputs,columns,compress):
    terms,program=refined.prepare(inputs,columns,(1,),compress)
    periods=program[0][0] if compress else dot.schedule(inputs,columns[0])[0]
    arr=[[(p[0],lo[0],hi[0]) for p,lo,hi in row] for row in terms]
    return arr,periods


def kernel(spec):
    arr,periods=spec
    states={0:(0,0,0)}
    for terms,m in zip(arr,periods,strict=True):
        newer={}
        for p,lo,hi in states.values():
            for v,small,large in terms:
                u=ref.rn(p+v)
                cell=u%m if m else u
                added=(u-p)*I
                l,r=lo+added-large,hi+added-small
                if cell in newer:
                    rep,a,b=newer[cell]
                    newer[cell]=(rep,min(l,a),max(r,b))
                else:
                    newer[cell]=(u,l,r)
        states=newer
    need(len(states)==1,"last state")
    return next(iter(states.values()))[1:]


def batch(name,x,w):
    reference,raw=dot.solve(x,w)
    result,small=refined.solve(x,w)
    need(reference==result,"input drift")
    old,new=build(x,w,False),build(x,w,True)
    runners=dict(old=lambda:dot.solve(x,w)[0],new=lambda:refined.solve(x,w)[0],
                 old_core=lambda:kernel(old),new_core=lambda:kernel(new))
    for fn in runners.values():
        need(fn()==reference,"different objectives")
    attempts=max(1,min(64,12000//raw["transitions"]))
    measurements={k:[] for k in runners}
    rng=Random(9204)
    order=list(runners)
    for rep in range(7):
        rng.shuffle(order)
        for key in order:
            fn=runners[key]
            start=perf_counter_ns()
            for _ in range(attempts):
                value=fn()
            measurements[key].append((perf_counter_ns()-start)//attempts)
            need(value==reference,"changed after warmup")
    return dict(case=name,alternatives=prod(map(len,x)),old_work=raw["transitions"],
                new_work=small["transitions"],batch=attempts,
                median_ns={name:median(vals) for name,vals in measurements.items()},
                measurements_ns=measurements)


def main():
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    files=(Path(__file__),refined,dot,dot.fp)
    src=hashes(*files)
    data=[batch(*x) for x in cases()]
    need(src==hashes(*files),"unstable source")
    for row in data:
        print(row["case"],row["old_work"],row["new_work"],row["median_ns"])
    if args.write:
        record("timing.json",dict(sources=src,rows=data),True)


if __name__=="__main__":
    main()
