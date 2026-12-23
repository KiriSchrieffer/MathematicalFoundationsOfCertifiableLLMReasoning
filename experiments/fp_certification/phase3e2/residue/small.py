"""Exhaust input and comparison domains, including labels outside emergency bands."""
from itertools import product
from math import prod
from pathlib import Path
from copy import deepcopy
import sys
import psutil
from ..trial.config import wire,write,require,signature
from ...phase3c.small import synthetic
from ...phase3c import arithmetic as fp
from ..rounding.verify import partitions
from . import prove,replay,score


def run():
    psutil.Process().cpu_affinity([7])
    outputs=[]
    rejected=0
    for rep in range(12):
        v=3+(rep%3==0)
        k=3+rep%3
        d=(8,16,32,5)[rep%4]
        w,_=synthetic(v,k,d,rep+91)
        w["Q"]=[[0]*d for _ in range(d)]
        if rep==10:w["U"]=[[row[0]]*v for row in w["U"]]
        table=dict(source=signature(w),groups=[])
        seen=set()
        for axes in partitions(k,v):
            for token in product(*axes):
                require(token not in seen,"overlap")
                seen.add(token)
            mass=prod(map(len,axes))
            if mass==1:continue
            m=max(map(max,axes))
            table["groups"].append(dict(axes=axes,obligations=[dict(rival=t) for t in range(v) if t!=m],
                   mass=mass,fixed=True,votes=dict(H=False,N=False,prior=False,aggregate31=False)))
        require(len(seen)==v**k,"domain incomplete")
        cert=prove.many(w,table)
        replay.verify(w,table,cert)
        rows,checks=score.cross(w,table,cert)
        statuses={}
        for token in seen:
            r=fp.forward(w,token)
            gap=r[max(token)]-max(x for i,x in enumerate(r) if i!=max(token))
            statuses[token]=int(gap>0)
        for i,row in enumerate(rows):
            require(sum(statuses[t] for t in product(*table["groups"][i]["axes"]))==row["positive"],"wrong counts")
        outputs.append(dict(shape=[v,k,d],rep=rep,checks=checks,total=len(seen),positive=sum(statuses.values()),
              certified=sum(r["mass"] for r in rows if r["linked"]),singletons=len(seen)-checks["members"],
              digest=signature(cert)))
        if rep==0:
            for key,value in [("model","100"),("cap",-1),("directions",[]),("price",[0,0]),
                            ("rival",-7),("states",[]),("identity","203"),("group",23)]:
                bad=deepcopy(cert)
                z=bad["body"][0]
                place=bad if key=="model" else (z if key in z else z["directions"][0])
                if place[key]==value:value=["x"]
                place[key]=value
                try:replay.verify(w,table,bad)
                except (ArithmeticError,ValueError,RuntimeError,AssertionError):rejected+=1
                else:raise ValueError("undetected mutation "+key)
    return dict(rejected=rejected,results=outputs)


if __name__=="__main__":
    path=Path(__file__).with_name("small.json")
    receipt=run()
    if "--save" in sys.argv:write(path,wire(receipt))
    else:require(path.read_bytes()==wire(receipt),"changed synthetic trial")
    print(len(receipt["results"]),receipt["rejected"],sum(r["total"] for r in receipt["results"]),
            sum(r["checks"].get("audited",0) for r in receipt["results"]))
