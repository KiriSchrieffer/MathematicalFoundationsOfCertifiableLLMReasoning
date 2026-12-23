"""Post hoc witness list. Recompute each missed prediction without feeding it to the tree."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import gzip
import json
import numpy as np

from ..phase3c import arithmetic,checker
from .. import preflight
from .worker import ROOT,HERE,load,read,require,frozen
from .report import write_table


def linear_id(x):
    a,b,c,q=x
    return ((a*64+b)*64+c)*64+q


def missing(panel,seed):
    p=ROOT/panel/str(seed)
    status=read(p/"assessment.json")
    expect=status["policies"]["signal"]["levels"][-1]
    if not expect["half_missed"]:
        return []
    failure=set(np.load(p/"fail.npy",allow_pickle=False).tolist())
    low=set(np.load(p/"low.npy",allow_pickle=False).tolist())
    data=json.loads(gzip.decompress((p/"signal.json.gz").read_bytes()))
    remaining={}
    for index,(root,depth,axes,b,h,n,t,g) in enumerate(data["records"]):
        cohort=[linear_id(x) for x in product(*axes)]
        if depth==0:
            for value in cohort:
                if value not in failure:
                    remaining[value]=None
        if h:
            for value in cohort:
                remaining.pop(value,None)
        else:
            mixed=any(value in failure for value in cohort)
            for value in cohort:
                if value in remaining:
                    remaining[value]=(index,depth,n,mixed,t,g)
    require(len(remaining)==expect["half_missed"],"missing input count")
    w,_=load(panel,seed,p)
    rows=[]
    for value,(index,d,n,mixed,t,g) in sorted(remaining.items()):
        x=tuple(int(a) for a in np.unravel_index(value,(64,)*4))
        y=arithmetic.forward(w,x)
        require(preflight.forward(w,x)==y,"integer paths differ")
        m=max(x)
        j=max((r for r in range(64) if r!=m),key=y.__getitem__)
        gap=Fraction(y[m]-y[j],arithmetic.ONE)
        require(gap>0 and (value in low)==(gap<=Fraction(1,100)), "not a missed positive")
        rows.append(dict(cohort=panel,seed=seed,input_id=value,t0=x[0],t1=x[1],t2=x[2],t3=x[3],
                         target=m,rival=j,exact_margin=str(gap),margin=float(gap),low=int(value in low),
                         terminal_record=index,depth=d,size=n,contains_failure=int(mixed),
                         F4_ticks44=t,gate_ticks44=g))
    return rows


def main():
    plan=frozen()
    allrows=[]
    for panel in ("official","prospective"):
        rows=[]
        for seed in plan[panel]:
            rows.extend(missing(panel,seed))
        print(panel,len(rows),Counter((r["contains_failure"],r["low"]) for r in rows))
        allrows.extend(rows)
    write_table(HERE/"report"/"missed_inputs.csv",allrows)


if __name__=="__main__":
    main()
