"""Offline split optima on the selected terminal rectangles.

No pre-existing full output value or membership label is an argument to the
actual certification predicate. Knowing all potential outcomes for choosing
a split tree *is* a retrospective oracle. No deployment benefit is claimed.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse,json

from .diagnose import Evidence,rect_key,route
from .frozen import Frozen,decode,identifier,require,wire,sha
from .report import ROOT,load,profile,shape
from .ferrers import forest_curve


def curves(g,proof,xdata):
    """All legal axis decisions, only when combining labels may lose a bound."""
    axes=g["axes"]
    reduced=[i for i,a in enumerate(axes) if len(a)>1]
    ids=shape(g)
    truth=profile(g,"truth")["at_most_cuts"]
    f4=profile(g,"F4")["at_most_cuts"]
    if f4[-1]==truth[-1]:
        # Same singleton support implies identical entire curves under the
        # sandwich F4 <= F4|H <= F4|H|P <= truth at every rectangle.
        require(f4==truth,"unexpected support inconsistency")
        return {name:f4 for name in ("F4","H","P0","P31","truth")},0,0,{}
    members={r["id"]:r for r in g["member_evidence"]}
    if not reduced:
        target=xdata[g["positives"][0]]
        return {name:[int(target["min_cuts_rule"][name] is not None)] for name in ("F4","H","P0","P31")} | {"truth":[1]},0,0,{}
    need=route(proof(),axes)
    active={}
    group_predicate=need["proof"]

    @lru_cache(None)
    def solve(rowset,colset):
        present=[ids[r][c] for r,c in product(rowset,colset)]
        rect=rect_key([sorted(set(decode(i)[a] for i in present)) for a in range(4)])
        top=len(present)
        # A terminal containing a known F0 failure has a universal 0 ceiling.
        # For the all-correct case, compute the H, P0, P31 rules separately.
        if any(i in g["failures"] for i in present):
            ok={name:False for name in ("F4","H","P0","P31","truth")}
        elif all(members[i]["F4_ticks44"]>=16 for i in present):
            ok={name:True for name in ("F4","H","P0","P31","truth")}
        else:
            ok={**group_predicate(rect),"truth":True}
            for name in ("F4","H","P0","P31"):
                if ok[name]:
                    require(all(xdata[i]["min_cuts_rule"][name] is not None for i in present),"not hereditary")
        profiles={name:[top if v else 0] for name,v in ok.items()}
        if ok["F4"] or not ok["truth"] and all(i in g["failures"] for i in present):
            return profiles
        for axis,domain in enumerate([rowset,colset]):
            # Last active index is fixed on the second side to remove symmetric cuts.
            for bits in range(1,1<<(len(domain)-1)):
                side=tuple(t for j,t in enumerate(domain) if bits>>j & 1)
                rest=tuple(t for t in domain if t not in side)
                L,R=((solve(side,colset),solve(rest,colset)) if axis==0
                     else (solve(rowset,side),solve(rowset,rest)))
                for name in profiles:
                    if ok[name]:
                        continue
                    for lc,lv in enumerate(L[name]):
                        for rc,rv in enumerate(R[name]):
                            budget=lc+rc+1
                            v=profiles[name]
                            if budget>=len(v):
                                v.extend([0]*(budget-len(v)+1))
                            if lv+rv>v[budget]:
                                v[budget]=lv+rv
        for name,v in profiles.items():
            for index in range(1,len(v)):
                v[index]=max(v[index],v[index-1])
            while len(v)>1 and v[-1]==v[-2]:
                v.pop()
        return profiles
    out=solve(tuple(range(len(ids))),tuple(range(len(ids[0]))))
    require(out["F4"]==f4 and out["truth"]==truth,"direct vs Ferrers DP")
    expected={name:sum(xdata[i]["min_cuts_rule"][name] is not None for i in g["positives"])
              for name in ("F4","H","P0","P31")}
    require(all(out[name][-1]==value for name,value in expected.items()),"positive subset reached")
    cache=group_predicate.cache_info().misses
    states=solve.cache_info().misses
    details={}
    solve.cache_clear()
    group_predicate.cache_clear()
    return out,states,cache,details


def run():
    archive=load()
    records=[]
    for model in archive:
        @lru_cache(None)
        def get():
            return Evidence(Frozen(model["cohort"],model["seed"]))
        by_id={r["input_id"]:r for r in model["inputs"]}
        for g in model["groups"]:
            outputs,count,checks,_=curves(g,get,by_id)
            records.append(dict(key=g["key"],profiles=outputs,exact_dp_states=count,
                                computed_envelopes=checks))
        if get.cache_info().currsize:
            ev=get()
            ev.edge.cache_clear()
            ev.e.slot.cache_clear()
            ev.e.res.cache_clear()
            ev.e.k.alpha.cache_clear()
            ev.e.k.beta.cache_clear()
            ev.e.k.direction.cache_clear()
            get.cache_clear()
    opt={}
    for name in ("F4","H","P0","P31","truth"):
        opt[name]=forest_curve([r["profiles"][name] for r in records])
    return dict(scope="offline plans restricted to the held-in terminal cells, no deployment claim",
                action="one binary split of a current leaf along one axis, arbitrary nonempty strict subset",
                curves=opt,records=records,src=sha(Path(__file__).read_bytes()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    dest=ROOT/"frontiers.json"
    archive=run()
    if args.write:
        with dest.open("xb") as out:
            out.write(wire(archive))
    require(dest.read_bytes()==wire(archive),"frontier drift")
    print({k:(a[-1],len(a)-1) for k,a in archive["curves"].items()})
