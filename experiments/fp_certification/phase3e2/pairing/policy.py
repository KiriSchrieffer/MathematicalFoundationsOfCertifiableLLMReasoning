"""Use only initial status and paid two-child replies. No score-based tie breaking."""
from fractions import Fraction
from functools import lru_cache
from heapq import heappush,heappop
from time import perf_counter
from math import prod
from ..information import deploy as d
from ..pipeline import require
import numpy as np

SPECIAL={3:1,6:2,11:4,13:5,23:9}
METHODS=("Largest","Paired","Boolean","Middle","Signal")


@lru_cache(None)
def plan(ns,rule):
    v=prod(ns)
    require(v>=2 and rule in METHODS[:2],"no nontrivial split")
    if rule=="Largest":
        i=ns.index(max(ns))
        return v,False,i,ns[i]//2
    rare=any(a in SPECIAL for a in ns)
    offers=[]
    for i,a in enumerate(ns):
        if a==1:continue
        if rare:
            if a not in SPECIAL:continue
            b=SPECIAL[a]
        elif a in (5,7):b=a//2
        else:b=next(k for k in range(a//2,0,-1) if k not in SPECIAL and a-k not in SPECIAL and 5*k>=2*a)
        offers.append((Fraction(b if rare else -b,a),i,b))
    _,i,b=min(offers)
    return (v//ns[i])*b,rare,i,b


def sequence(test,n,shape,rule):
    """A fixed queue priority, then insertion time. The sibling statuses cost one cut."""
    nodes=[]
    order=0
    unknown=n*prod(shape)
    def place(root,box,initial=False):
        nonlocal order,unknown
        good=test(root,box)
        require(not (initial and good),"empty obstacle claim")
        lengths=tuple(map(len,box))
        count=prod(lengths)
        if good:unknown-=count
        elif count>1:
            size,urgent,axis,left=plan(lengths,rule)
            heappush(nodes,(-size,not urgent,order,root,box,axis,left))
            order+=1
    for root in range(n):place(root,tuple(tuple(range(c)) for c in shape),True)
    yield unknown
    while nodes:
        _,_,_,root,box,i,b=heappop(nodes)
        place(root,box[:i]+(box[i][:b],)+box[i+1:])
        place(root,box[:i]+(box[i][b:],)+box[i+1:])
        yield unknown


def run(table,shape,name):
    if name in d.METHODS:return d.method(table,shape,name)
    start=perf_counter()
    device=d.Tests(table,False)
    curve=np.fromiter(sequence(device,len(table),shape,name),np.uint32)
    cuts=len(curve)-1
    require(len(device.actions)==2*cuts and device.queries==len(table)+2*cuts,"ledger")
    return dict(cuts=cuts,rechecks=device.queries,directional_visits=device.work,terminal=int(curve[-1]),
                seconds=perf_counter()-start),device.actions.tobytes(),curve
