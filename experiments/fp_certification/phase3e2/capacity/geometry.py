"""Post-check for component-wise exactness and unknown-horizon capacity."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import gzip
import json
from .frontier import _chains, _bits, _positive
from .sequence import stream
from .survey import _read, _hash, HERE, SELF, verify_sources, DEVELOPMENT
from experiments.fp_certification.phase3c.checker import require


def overlap_width(row_masks):
    """Maximum number of chains touched by one column for this chain partition."""
    chains=_chains(row_masks)
    active=Counter(j for c in chains for j in _bits(c[-1][0]))
    return max(active.values(),default=0), max(map(len,chains),default=0)


def witness_p5(rows):
    """Find a connected 2K2 obstruction to component-wise nesting."""
    m=max((r.bit_length() for r in rows),default=0)
    for flip in (False,True):
        masks=[sum((r>>j&1)<<i for i,r in enumerate(rows)) for j in range(m)] if flip else rows
        for i,r in enumerate(masks):
            for j,s in enumerate(masks[:i]):
                if ((r&~s) and (s&~r) and (r&s)):
                    return dict(transposed=flip,centers=[i,j],
                                opposite=[_bits(r&~s)[0],_bits(r&s)[0],_bits(s&~r)[0]])
    return None


def direct(rows):
    """Exact DP over supports, only for exceptional small residual surfaces."""
    index={(i,j):k for k,(i,j) in enumerate((i,j) for i,r in enumerate(rows) for j in _bits(r))}
    if len(index)>16 or len(rows)>8:
        raise ValueError("fallback limited to 16 edges and 8 rows")
    max_steps=len(set(rows)-{0})
    actions=set()
    for chosen in range(1,1<<len(rows)):
        selection=_bits(chosen)
        common=rows[selection[0]]
        for i in selection[1:]:
            common &= rows[i]
        mask=common
        while mask:
            actions.add(sum(1<<index[i,j] for i,j in product(selection,_bits(mask))))
            mask=(mask-1)&common
    # Exact arbitrary disjoint certificates; zero increments permit waiting.
    levels=[{0}]
    opt=[0]
    for k in range(max_steps):
        prev=levels[-1]
        vals=prev|{state|box for state in prev for box in actions if not box&state}
        levels.append(vals)
        opt.append(max(a.bit_count() for a in vals))
    require(opt[-1]==len(index),"incomplete exact fallback")
    # Among all legal orders, retain the best worst-prefix value for each state.
    rating={0:Fraction(1)}
    for k in range(1,max_steps+1):
        old=rating
        rating={}
        for state,score in old.items():
            for choice in actions|{0}:
                if choice&state:
                    continue
                next_state=state|choice
                candidate=min(score,Fraction(next_state.bit_count(),opt[k]))
                if next_state not in rating or candidate>rating[next_state]:
                    rating[next_state]=candidate
    return dict(optimum=opt,best_ratio=str(max(rating.values())),actions=len(actions))


def model(panel,seed):
    folder=HERE/"results"/"retrospective"
    name=f"{panel}-{seed}"
    meta=json.loads((folder/f"{name}.json").read_bytes())
    actual=gzip.decompress((folder/f"{name}.json.gz").read_bytes())
    require(_hash(actual)==meta["evidence_sha256"],"evidence drift")
    entries=json.loads(actual)["entries"]
    stats=Counter()
    exceptions=[]
    minimum=Fraction(1)
    width=Counter()
    for e in entries:
        rows=e["rows"]
        breadth,h=overlap_width(rows)
        width[breadth]+=1
        if breadth<=1:
            opt=e["lower"]
            schedule=stream(rows)
            require(schedule["optimal_curve"]==opt and schedule["all_orders_exact"],"chain path mismatch")
            require(witness_p5(rows) is None,"P5 on disconnected chains")
            worst=min((Fraction(a,b) for a,b in zip(schedule["covered"][1:],opt[1:],strict=True)),default=Fraction(1))
            # If multiple chains exist, exact prefix optimality is only
            # asserted when the computed ratio equals one.
            if e["width"]>1:
                require(worst==1,"exact unknown-horizon claim unavailable")
        else:
            path=witness_p5(rows)
            require(path is not None,"missing forbidden path")
            tiny=direct(rows)
            opt=tiny["optimum"]
            worst=Fraction(tiny["best_ratio"])
            require(len(opt)==len(e["lower"]),"curve size")
            for b,q in enumerate(opt):
                require(e["lower"][b]<=q<=min(e["upper"][b],e["lower"][min(len(opt)-1,b*breadth)]),
                        "width sandwich violated")
            exceptions.append(dict(seed=seed,panel=panel,index=e["cell"],rows=rows,witness=path,
                                   chain_curve=e["lower"],**tiny))
        minimum=min(worst,minimum)
        stats["cells"]+=1
        stats["support"]+=e["support"]
        stats["component_chain"]+=breadth<=1
        stats["component_chain3"]+=breadth<=1 and h<=3
        stats["horizon_conflict"]+=worst<1
        stats["sum_of_saturation_costs"]+=opt.index(e["support"])
        for b in range(1,5):
            stats[f"per_cell_k{b}"]+=opt[min(len(opt)-1,b)]
            stats[f"k{b}_chain_confined_loss"]+=opt[min(len(opt)-1,b)]-e["lower"][min(len(opt)-1,b)]
    return dict(seed=seed,panel=panel,totals=dict(stats),overlap_width=dict(width),
                support_exceptions=exceptions,worst_exact_ratio=str(minimum))


def report():
    release,config=verify_sources()
    original=json.loads((HERE/"results"/"retrospective"/"summary.json").read_bytes())
    require(all(_hash((HERE/f).read_bytes())==original["sources"][f] for f in SELF),"source drift")
    results=[model(p,s) for p in ("official","prospective") for s in config["config"]["cohorts"][p]]
    totals={}
    for key in ("official","prospective","all"):
        subset=[r for r in results if r["panel"]==key or key=="all"]
        stats=Counter()
        w=Counter()
        for r in subset:
            stats.update(r["totals"])
            w.update(r["overlap_width"])
        totals[key]=dict(geometry=dict(stats),overlap_width=dict(w),
                         worst_exact_ratio=str(min(Fraction(r["worst_exact_ratio"]) for r in subset)))
    return dict(geometry_sha256=_hash(Path(__file__).read_bytes()),
                summary_sha256=_hash((HERE/"results"/"retrospective"/"summary.json").read_bytes()),
                totals=totals,models=results)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    r=report()
    p=HERE/"results"/"geometry.json"
    if args.write:
        with p.open("x",encoding="utf8",newline="\n") as f:
            json.dump(r,f,indent=2)
    else:
        require(json.loads(json.dumps(r))==json.loads(p.read_bytes()),"geometry result changed")
    print(r["totals"])
