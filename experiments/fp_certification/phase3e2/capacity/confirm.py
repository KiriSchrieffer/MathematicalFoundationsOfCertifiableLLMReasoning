"""Prospective fixed-surface capacity. No seed argument, files, labels or F0 calls.

The input contract is the trusted start/edge pair from pipeline.stage(w,lib).
The prior complement is inherited from that stage. A raw weight replay checks
every local edge, pivot and disjoint residual address used by this module.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, groupby
from math import prod
from time import perf_counter
import json

import numpy as np

from . import confirm_check as check
from .frontier import _chains, solve
from .sequence import stream
from .sandwich import envelope

KIND=("competitive","greedy","fixed")
CURVES=("lower","upper",*KIND)
LIMIT=12
T=16
VERSION="confirm-1"


def _at(a,k):
    return a[min(k,len(a)-1)]


def _gap(values,den):
    return min((Fraction(a,b) for a,b in zip(values,den,strict=True) if b),default=None)


def _schedule(rows,anchors,greedy):
    remaining=list(range(len(anchors)))
    covered=[0]*len(rows)
    path=[]
    while remaining:
        def gain(key):
            a,b=anchors[key]
            return sum((b&~covered[i]).bit_count() for i in range(len(rows)) if a>>i&1)
        key=max(remaining,key=gain) if greedy else remaining[0]
        remaining.remove(key)
        x,y=anchors[key]
        r=c=0
        for i in range(len(rows)):
            if x>>i&1:
                extra=y&~covered[i]
                if extra:
                    check.require(not c or c==extra,"new contribution is not a rectangle")
                    r|=1<<i
                    c=extra
                    covered[i]|=c
        check.require(r and c,"anchor without a private member")
        path.append((r,c))
    return path


def _decompose(start):
    for number,(root,axes,ids,m) in enumerate(start):
        free=[i for i,a in enumerate(axes) if len(a)>1]
        if len(free)<=2:
            yield number,root,axes,ids,m,None
        else:
            # Conditional refinement for a legal third free position.
            i=min(free,key=lambda x:(len(axes[x]),x))
            for token,key in zip(axes[i],ids[i],strict=True):
                a,e=axes.copy(),ids.copy()
                a[i],e[i]=[token],[key]
                yield number,root,a,e,m,(i,token)


def _cell(meta,edge,verified):
    number,parent,axes,ids,m,slice_key=meta
    free=[i for i,a in enumerate(axes) if len(a)>1]
    i,j=(free+[p for p in range(4) if p not in free])[:2]
    total=prod(map(len,axes))
    fixed=edge[[ids[p][0] for p in range(4) if p not in (i,j)]].sum(axis=0)
    p = dict(cell=number,parent=parent,refinement=slice_key,size=total,free=len(free))
    if len(free)<2:
        # Candidate uses a direct one-axis table. The oracle rebuilds separate
        # K-way sums with independent addresses even in the flat case.
        z=edge[ids[i]]+fixed+edge[ids[j][0]]
        z[:,m]=T
        rows=(z.min(axis=1)>=T).astype(int).tolist()
        check.require(rows==check.literal_masks(ids,m,i,j,verified),"flat support disagreement")
        n=sum(rows)
        curve=[0,n] if n else [0]
        p.update(h=int(bool(n)),width=int(bool(n)),overlap=int(bool(n)),support=n,
                 exact=True,whole=int(total==n)*total,rows=rows)
        for name in (*CURVES,"allocation_upper"):
            p[name]=curve
        return p

    a=np.delete(edge[ids[i]]+fixed,m,axis=1).tolist()
    b=np.delete(edge[ids[j]],m,axis=1).tolist()
    candidate=solve(a,b,T)
    rows=candidate["rows"]
    check.require(rows==check.literal_masks(ids,m,i,j,verified),"two-axis mask disagreement")
    chain=_chains(rows)
    anchors,lower,upper,overlap=check.verify_chains(rows,chain)
    h=len(anchors)
    check.require(lower==candidate["lower"] and all(a<=b for a,b in
                  zip(upper,candidate["upper"],strict=True)),"alternative DP mismatch")
    width=len(axes[j])
    route=stream(rows,limit=LIMIT)
    check.require(route["optimal_curve"]==lower,"order vs lower")
    proposed=[(sum(1<<x for x in u),sum(1<<y for y in v)) for u,v in route["positive"]]
    paths=dict(competitive=proposed,greedy=_schedule(rows,anchors,True),fixed=_schedule(rows,anchors,False))
    values=check.check_paths(rows,width,paths,lower,anchors,len(chain)==1)
    check.require(values["competitive"]==route["covered"],"prefix coverage mismatch")
    # Independent scalar-envelope check, trying both fixed orientations.
    forward,reverse=envelope(a,b,T),envelope(b,a,T)
    band,swap=(forward,False) if forward["uncertain"]<=reverse["uncertain"] else (reverse,True)
    for rank,row in enumerate(band["order"]):
        for v,(inner,outer) in enumerate(zip(band["inner_starts"],band["outer_starts"],strict=True)):
            member=(rows[v]>>row)&1 if swap else (rows[row]>>v)&1
            check.require(int(inner<=rank)<=member<=int(outer<=rank),"bad ordered envelope")
    allocation_upper=upper[:]
    tiny=check.tiny(rows,width) if overlap>1 else None
    if tiny is not None:
        check.require(all(l<=x<=u for l,x,u in zip(lower,tiny,upper,strict=True)),"unrestricted optimum")
        upper=tiny
        if tiny==lower:
            allocation_upper=tiny
    support=candidate["support"]
    check.require(lower[-1]==upper[-1]==support and len(lower)==h+1,"saturation mismatch")
    p.update(h=h,width=len(chain),overlap=overlap,support=support,whole=int(total==support)*total,
         exact=lower==upper,lower=lower,upper=upper,allocation_upper=allocation_upper,
         band_uncertain=int(band["uncertain"]),rows=rows,axes=(i,j),columns=width,
         active=-1 if candidate["active"] is None else len(candidate["active"]),
         exact_order=bool(len(chain)<=1 and route["all_orders_exact"]),
         tiny_verified=tiny is not None,paths=paths,**values)
    return p


def _scope(entries,stop):
    totals={name:[0]*(stop+1) for name in CURVES}
    minima={name:None for name in KIND}
    ties=Counter({state+name:0 for name in ("greedy","fixed") for state in ("beat_","lost_to_","equal_")})
    for rec in entries:
        for name,curve in totals.items():
            for k in range(1,len(curve)):
                curve[k]+=_at(rec[name],k)
        if not rec["support"]:
            continue
        score={name:_gap(rec[name],rec["upper"]) for name in KIND}
        for name,value in score.items():
            old=minima[name]
            if old is None or value<old[0]:
                index=next(k for k in range(1,len(rec[name])) if Fraction(rec[name][k],rec["upper"][k])==value)
                minima[name]=(value,rec["cell"],index,rec["refinement"])
        for name in ("greedy","fixed"):
            gap=score["competitive"]-score[name]
            ties[("beat_" if gap>0 else "lost_to_" if gap<0 else "equal_")+name]+=1
    worst={key:None if item is None else dict(ratio=str(item[0]),cell=item[1],
           budget=item[2],refinement=item[3]) for key,item in minima.items()}
    return dict(roots=len(entries),stage_cells=len(set(r["cell"] for r in entries)),
             stage_parents=len(set(r["parent"] for r in entries)),inputs=sum(r["size"] for r in entries),
             support=sum(r["support"] for r in entries),whole=sum(r["whole"] for r in entries),
             roots_without_matching_bounds=sum(not r["exact"] for r in entries),
             prefix_perfect=sum(bool(r["support"]) and r["competitive"]==r["upper"] for r in entries),
             exact_single_chain_conflicts=sum(r.get("exact_order",False) and
                               r["competitive"]!=r["lower"] for r in entries),
             curves=totals,worst_vs_upper=worst,competitive_pairwise=dict(sorted(ties.items())))


def _rle(steps):
    return [[int(delta),sum(1 for _ in batch)] for delta,batch in groupby(steps)]


def _diff(items):
    return [b-a for a,b in zip(items,items[1:])]


def _pool(entries):
    # Each curve in this relaxation is concave. The merged optimum ranks
    # feasible marginal counts, with prior steps of a cell first on ties.
    moves=[]
    high=[]
    gains={n:[] for n in KIND}
    for r in entries:
        lower,upper=_diff(r["lower"]),_diff(r["allocation_upper"])
        inc={n:_diff(r[n]) for n in KIND}
        for series in (lower,upper,inc["greedy"]):
            check.require(series==sorted(series,reverse=True) and all(x>=0 for x in series),"nonconcave allocation")
        moves.extend(zip(lower,inc["competitive"],strict=True))
        high.extend(upper)
        gains["greedy"].extend(inc["greedy"])
        gains["fixed"].extend(inc["fixed"])
    moves.sort(key=lambda z:-z[0])
    gains["competitive"]=[s[1] for s in moves]
    gains["greedy"].sort(reverse=True)
    low=[s[0] for s in moves]
    high.sort(reverse=True)
    steps={"lower":low,"upper":high,**gains}
    arrays={name:list(accumulate(raw,initial=0)) for name,raw in steps.items()}
    n=len(low)
    check.require(len(set(a[-1] for a in arrays.values()))==1,"unequal global support")
    use=sorted({0,n,*[1<<j for j in range(n.bit_length()) if 1<<j<=n]})
    sample={key:[a[x] for x in use] for key,a in arrays.items()}
    worst={}
    for name in KIND:
        check.require(all(x<=y<=z for x,y,z in zip(arrays[name],arrays["lower"],arrays["upper"],strict=True)),
                      "global schedule")
        value=_gap(arrays[name],arrays["upper"])
        worst[name]=str(value) if value is not None else None
    return dict(budget=use,curves=sample,worst_vs_upper=worst,
                allocation_exact=low==high,lower_delta_count=_rle(low),upper_delta_count=_rle(high),
                schedule_sha256=sha256(check.encode(steps)).hexdigest())


def _geometry(entries):
    two=[t for t in entries if t["free"]==2]
    result={}
    for attr in ("width","overlap","h","active"):
        result[attr]={str(k):v for k,v in sorted(Counter(r[attr] for r in two).items())}
    result.update(two=len(two),two_inputs=sum(r["size"] for r in two),
        two_zero=sum(not r["support"] for r in two),two_full=sum(bool(r["whole"]) for r in two),
        mixed=sum(0<r["support"]<r["size"] for r in two),nested=sum(r["width"]<=1 for r in two),
        nested3=sum(r["width"]<=1 and r["h"]<=3 for r in two),
        component_chain=sum(r["overlap"]<=1 for r in two),
        mixed_active_nested=sum(0<r["support"]<r["size"] and r["active"]>1 and r["width"]==1 for r in two),
        envelope_exact=sum(r["band_uncertain"]==0 for r in two),
        envelope_uncertain=sum(r["band_uncertain"] for r in two),
        tiny_checked=sum(r["tiny_verified"] for r in two),
        all_by_free=[sum(t["free"]==i for t in entries) for i in range(3)])
    return result


def run(w,start,edge):
    """Return a canonical JSON-compatible report, without F0 or training data.

    ROOT in this report means one disjoint product after first-maximum
    partitioning, and optional fixed third-axis refinement. Each budget unit
    buys one certified positive rectangle. The trusted stage prelude is held
    fixed. Conditional cumulative coverage does not audit that prior prelude.
    """
    t0=perf_counter()
    normalized,reference,binding=check.inputs(w,start,edge)
    t1=perf_counter()
    entries=[]
    proofs=sha256()
    for spec in _decompose(normalized):
        entry=_cell(spec,edge,reference)
        proofs.update(check.encode(entry)+b"\n")
        entries.append(entry)
    check.require(sum(p["size"] for p in entries)==binding["residual_inputs"],"slice mass")
    t2=perf_counter()
    choice=[p for p in entries if p["h"]>=2]
    three=[p for p in choice if p["h"]==3 and p["width"]==1]
    conflict=[p for p in choice if p.get("exact_order") and p["competitive"]!=p["lower"]]
    two=[p for p in entries if p["free"]==2]
    modest=[p for p in two if p["width"]==1 and p["h"]<=3]
    groups={"all":entries,"two":two,"choice":choice,"nested_up_to_three_nonempty":modest,
            "three":three,"conflict":conflict}
    stop=max([4]+[p["h"] for p in entries])
    scopes={name:_scope(rows,stop) for name,rows in groups.items()}
    pooled={"all":_pool(entries),"choice":_pool(choice)}
    cost=sum(p["h"] for p in entries)
    prior=check.D-binding["residual_inputs"]
    sliced_whole=scopes["all"]["whole"]
    per_parent=Counter()
    size=Counter()
    for record in entries:
        per_parent[record["cell"]]+=record["support"]
        size[record["cell"]]+=record["size"]
    direct=sum(s for i,s in size.items() if per_parent[i]==s)
    support=scopes["all"]["support"]
    cap_first=scopes["all"]["curves"]["lower"][1]
    choice_data=[{k:r[k] for k in ("cell","parent","refinement","axes","rows","columns","h","width",
                 "overlap","exact","lower","upper","competitive","greedy","fixed","paths")} for r in choice]
    ground=dict(domain=check.D,stage_prior=prior,additional_from_stage=support,whole_first=direct,
       added_vs_whole=support-direct,refined_whole=sliced_whole,added_vs_refined_whole=support-sliced_whole,
       added_vs_feasible_k1=support-cap_first,
       conditional_total=prior+support,whole_total=prior+direct,boxes_at_saturation=cost,
       stage_cells=len(normalized),sliced_cells=len(entries),extra_size_slices=len(entries)-len(normalized),
       third_axis_whole_unchanged=bool(direct==sliced_whole))
    levels={name:[prior+x for x in values] for name,values in scopes["all"]["curves"].items()}
    out=dict(version=VERSION,binding=binding,threshold_ticks=T,unit_bits=44,
        cost="disjoint positive rectangles, no cross-cell merging, fixed stage prelude excluded",
        information="full model-derived projected tables, unknown stopping budget for irrevocable streams",
        control="input cell order, chain index, increasing nonempty neighborhood, first on ties",
        scope="prior counted from trusted stage, full residual edge table independently rebuilt, no F0",
        global_coverage=ground,conditional_by_cap=levels,geometry=_geometry(entries),
        per_root_cap=list(range(stop+1)),by_root=scopes,pooled=pooled,choices=choice_data,
        proof_sha256=proofs.hexdigest())
    raw=check.encode(out)
    out=json.loads(raw)
    out["result_sha256"]=sha256(raw).hexdigest()
    t3=perf_counter()
    out["seconds"]=dict(rebuild_and_bind=t1-t0,solve_and_independent_checks=t2-t1,
                        reduce_and_seal=t3-t2,total=t3-t0)
    return out


def verify(w,start,edge,report):
    """Replay all testable claims. Timing is descriptive and is not a proof."""
    check.require(type(report) is dict and report.get("version")==VERSION,"wrong report")
    supplied=dict(report)
    supplied.pop("seconds",None)
    actual=run(w,start,edge)
    actual.pop("seconds")
    check.require(check.encode(actual)==check.encode(supplied),"changed capacity statement")
    return True
