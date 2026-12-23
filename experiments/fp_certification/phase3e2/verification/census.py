"""Label-dependent work. Only run after evidence has been generated, sealed and replayed."""
from collections import Counter
import csv
from itertools import product
from math import prod
from pathlib import Path
import json
import numpy as np
from ..scripts.restore import OLD,digest
from ..pipeline import D, load_packet, require, signature
from ...phase3c.arithmetic import forward,ONE


def ids(axes):
    for a,b,c,q in product(*axes):
        yield ((a*64+b)*64+c)*64+q


def history(panel,seed):
    p=OLD/"results"/panel/str(seed)
    record=json.loads((p/"complete.json").read_bytes())
    for name in ("fail.npy","low.npy","seal.json","assessment.json"):
        require(record["files"][name]==digest(p/name),"archive changed")
    old=json.loads((p/"assessment.json").read_bytes())
    negative=np.load(p/"fail.npy",allow_pickle=False)
    small=np.load(p/"low.npy",allow_pickle=False)
    require(len(negative)==old["failed"] and len(small)==old["low"],"old counts")
    with (OLD/"report"/"missed_inputs.csv").open(encoding="utf-8-sig") as f:
        missing={int(r["input_id"]) for r in csv.DictReader(f) if r["cohort"]==panel and int(r["seed"])==seed}
    require(len(missing)==old["policies"]["signal"]["levels"][4]["half_missed"],"missing rows")
    return negative,small,missing


def _pieces(cell,record):
    axes=cell[1]
    if type(record) is int:
        yield axes,record
        return
    for row in record:
        a=[[v for v in axis if subset>>v&1] for axis,subset in zip(axes[:-1],row[0],strict=True)]
        yield a+[axes[-1]],row[1]


def audit_cells(w,state,packet,failed,low,claimed,ceiling,old_misses=None):
    h,cells=state[:2]
    require(packet["header"]==h and h["weights"]==signature(w),"root table")
    nonpositive=np.zeros(D,np.bool_)
    near=np.zeros(D,np.bool_)
    for mask,table in [(nonpositive,failed),(near,low)]:
        require(table.ndim==1 and table.dtype==np.dtype("<u4") and (not len(table) or
              (table[-1]<D and np.all(table[1:]>table[:-1]))),"F0 IDs")
        mask[table]=True
    require(not np.any(nonpositive&near),"nonpositive low")
    # 0 = previously proved by the verified bulk pass; 1..3 positive refinements.
    state_ids=np.zeros(D,dtype=np.uint8)
    classes=("bulk","F4","H","N","negative","reverse","unknown")
    counters=Counter()
    groups=Counter()
    proofs={}
    for idx,(cell,tag) in enumerate(zip(cells,packet["claims"],strict=True)):
        for axes,kind in _pieces(cell,tag):
            name=("F4" if kind==0 else "negative") if type(kind) is int else (
                "unknown" if kind=="?" else kind)
            code=classes.index(name)
            pop=prod(map(len,axes))
            members=np.fromiter(ids(axes),dtype=np.uint32,count=pop)
            require(not state_ids[members].any() and pop==len(set(members.tolist())),"overlap")
            state_ids[members]=code
            groups[name]+=1
            counters[name+"_singles"]+=int(pop==1)
            counters[name+"_multi_inputs"]+=pop if pop>1 else 0
            if name in ("N","H","reverse"):
                for num,x in zip(members,product(*axes),strict=True):
                    y=forward(w,x)
                    truth=y[max(x)]>max(z for j,z in enumerate(y) if j!=max(x))
                    require(truth==bool(not nonpositive[num]),"integer/scan mismatch")
                    require(truth==(code<4),"incorrect terminal direction")
                    counters["independent_integer_visits"]+=1
            if old_misses:
                for x in members:
                    if int(x) in old_misses:
                        proofs[int(x)]=[idx,name,pop]
    areas=np.bincount(state_ids,minlength=7).tolist()
    check=sum(areas[:4])
    require(check==claimed and D-sum(areas[4:6])==ceiling and areas[0]==h["accepted"],"verifier areas")
    require(not np.any(state_ids[failed]<4),"F0 failure accepted")
    reject=(state_ids==4)|(state_ids==5)
    require(not np.any(reject & ~nonpositive),"negative certificate on strictly correct input")
    misses=np.flatnonzero((state_ids>=4)&~nonpositive)
    direct_low=int((state_ids[low]<4).sum())
    return dict(domain=D,acceptable=claimed,upper=ceiling,strict=D-len(failed),false_accept=0,
                false_reject=0,not_covered_correct=len(misses),remaining_correct=misses.tolist(),
                remaining_unknown=np.flatnonzero(state_ids==6).tolist(),low=len(low),certified_low=direct_low,
                populations=dict(zip(classes,areas)),leaf_counts=dict(groups),stats=dict(counters),
                old_recovery=proofs,independent_id_digest=__import__("hashlib").sha256(state_ids.tobytes()).hexdigest())
