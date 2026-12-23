"""Read-only cost and partition audit of the Phase 3D development traces.

The offline forest problem uses F4 outcomes only. The priority and FIFO
replays query a split's result only after spending its entire window cost.
F0 is used separately for purity, accounting and post hoc low-margin counts.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path

import numpy as np

from experiments.fp_certification.phase3c import arithmetic, checker
from experiments.fp_certification.phase3d import domains, layout


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "phase3d" / "results"
LIMITS = (256, 1024, 4096, 8192, 16384)


def verify(ok, why):
    if not ok:
        raise ArithmeticError(why)


@dataclass
class Split:
    population: int
    cost: int
    branches: int = 0
    gain: int = 0
    low: int = 0
    children: list = field(default_factory=list)


def optimum(nodes, roots, budget):
    """DAG longest weighted path with jump edges for whole skipped subtrees."""
    if budget < 0 or any(n.cost <= 0 or n.gain < 0 for n in nodes):
        raise ValueError("invalid cost, budget or gain")

    def visit(siblings, tail):
        current = tail
        for index in reversed(siblings):
            node = nodes[index]
            price = node.cost
            if price > budget:
                continue
            yes = visit(node.children, current)
            take = current.copy()
            np.maximum(current[price:], yes[:-price]+node.gain, out=take[price:])
            current = take
        return current
    return visit(roots, np.zeros(budget+1, np.int64))


def schedule(nodes, roots, budget, density):
    """Fixed order. No lookahead, no skipping siblings to fit the last window."""
    pending = []
    serial = 0

    def add(i):
        nonlocal serial
        n = nodes[i]
        # 6 is divisible by every possible split arity (1,2,3).
        verify(1 <= n.cost <= 3, "unexpected split arity")
        key = -(6*n.population//n.cost) if density else 0
        heappush(pending, (key, serial, i))
        serial += 1
    for i in roots:
        add(i)
    spent = gain = low = branches = 0
    while pending:
        _, _, i = heappop(pending)
        n = nodes[i]
        if spent + n.cost > budget:
            break
        spent += n.cost
        gain += n.gain
        branches += n.branches
        low += n.low
        for j in n.children:
            add(j)
    return dict(windows=spent, branches=branches, new_inputs=gain, new_low=low)


def profile(nodes, roots):
    capacity = sum(a.cost for a in nodes)
    curve = optimum(nodes, roots, capacity)
    verify(np.all(curve[1:] >= curve[:-1]) and int(curve[-1]) == sum(n.gain for n in nodes),
           "incorrect tree optimum")
    observations = []
    for b in LIMITS:
        best = int(curve[min(b,capacity)])
        fifo = schedule(nodes, roots, b, False)
        prioritized = schedule(nodes, roots, b, True)
        verify(max(fifo["new_inputs"], prioritized["new_inputs"]) <= best, "budget bound")
        observations.append(dict(budget=b, fifo=fifo, mass_per_window=prioritized, offline_optimum=best))
    return dict(actions=len(nodes), windows=capacity, branches=sum(n.branches for n in nodes),
                full_gain=int(curve[-1]), offline_min_windows_for_full_gain=int(np.argmax(curve)),
                budget_replay=observations)


def bins_to_counts(sizes, fail, low, passed):
    verify(not fail[passed].any(), "accepted a non-strict prediction")
    pure = fail == 0
    return Counter(covered=int(sizes[passed].sum()), covered_low=int(low[passed].sum()),
                   oracle=int(sizes[pure].sum()), oracle_low=int(low[pure].sum()),
                   mixed_groups=int(((0<fail)&(fail<sizes)).sum()),
                   mixed_correct=int((sizes[~pure]-fail[~pure]).sum()),
                   mixed_low=int(low[~pure].sum()), active_groups=int((sizes>0).sum()))


def group_windows(row, previous=None):
    """Reconstruct anchor and binary split geometry independently of extra.py."""
    if previous is not None:
        widths = [b-a for a,b in zip(previous[:3],previous[3:],strict=True)]
        axis = widths.index(max(widths))
        verify(widths[axis]>0,"unsplittable interval")
        left, right = list(previous), list(previous)
        left[axis+3] = left[axis] + widths[axis]//2
        right[axis] = left[axis+3]+1
        return [tuple(left), tuple(right)]
    _,m,n,_,_,cut,pattern = row
    if n == 0:
        return [(m,)*6]
    places = [p for p in range(3) if (1<<p)&pattern]
    answer = []
    for first in places:
        limits = [(m,m)]*3
        for i in places:
            limits[i] = ((cut,cut) if i==first else (0,cut-int(i<first)))
        if all(a<=b for a,b in limits):
            bottom,top = zip(*limits)
            answer.append(bottom+top)
    return answer


def population(seed):
    """Map outside IDs to root rows and reconstruct actual distinct score maxima."""
    with np.load(OLD/f"margins-{seed}.npz",allow_pickle=False) as f:
        ids, bins = f["ids"], f["bins"]
    verify(np.all(ids[1:]>ids[:-1]) and ids[-1]<64**4 and bins.shape==ids.shape,
           "incomplete outside ID set")
    bad = np.load(HERE.parent/f"phase3c/results/failed-{seed}.npy", allow_pickle=False)
    verify(np.array_equal(ids[bins==0], bad), "wrong F0 failures")
    x = np.asarray(np.unravel_index(ids,(64,)*4), dtype=np.int32).T.copy()
    q, m = x[:,3], x.max(axis=1)
    small = x[:,:3]<m[:,None]
    n = small.sum(axis=1)
    pat = small @ np.array([1,2,4],np.int32)
    cut = np.where(small, x[:,:3], -1).max(axis=1)
    key = ((q*64+m)*4+n)
    sub = ((key*65+cut+1)*8+pat)
    # A root can be identified from the input without knowing its margin.
    rows=layout.rows(seed,"refine")
    keys=np.array([(((r[0]*64+r[1])*4+r[2])*65+r[5]+1)*8+r[6] for r in rows])
    verify(np.all(keys[1:]>keys[:-1]),"ambiguous refine index")
    owner = np.searchsorted(keys,sub)
    verify(np.array_equal(keys[owner],sub),"missing owner")
    interior = np.zeros((64*64*4,64),bool)
    for a,b,c,S,*_ in layout.rows(seed,"in"):
        interior[(a*64+b)*4+c, S or [b]]=True
    inside = (n>0) | interior[key,m]
    for i in range(3):
        inside &= ~small[:,i] | interior[key,x[:,i]]
    verify(not inside.any(),"interior ID leaked")
    w=checker.load_official(seed)
    _,scores,_=arithmetic.front(w)
    ranks=np.empty((64,4,64),np.int32)
    for query,table in enumerate(scores):
        order={s:i for i,s in enumerate(sorted({s for pos in table for s in pos}))}
        ranks[query]=[[order[s] for s in pos] for pos in table]
    peak=np.maximum.reduce([ranks[q,i,x[:,i]] for i in range(4)])
    return rows,x[:,:3],bins,peak,owner


def summarize(seed):
    paired=json.loads((OLD/f"paired-{seed}.json").read_text("utf8"))
    extra=json.loads((OLD/f"extra-{seed}.json").read_text("utf8"))
    for path, signature in paired["sources"].items():
        verify(sha256((OLD.parent/path).read_bytes()).hexdigest()==signature,"changed DP source")
    rows,xyz,bins,peak,owner=population(seed)
    failure = bins==0
    low = (bins>0)&(bins<=4)
    order = owner.argsort()
    offsets = np.searchsorted(owner[order],np.arange(len(rows)+1))
    sizes=np.diff(offsets)
    verify(np.array_equal(sizes,[layout.cardinality(g) for g in rows]),"root count")
    branches=np.bincount(np.unique(owner*256+peak)//256,minlength=len(rows))
    with np.load(OLD/f"groups-{seed}.npz", allow_pickle=False) as f:
        verify(np.array_equal(f["refinepop"], np.stack((sizes,branches),axis=1)),
               "refinement maxima or count")
        certified=f["refineF4"]>0
        verify(all(np.array_equal(certified,f["refineF"+str(m)]>0) for m in (1,2,3)),
               "initial sets differ")
        inside=int(f["inpop"][f["inF4"]>0,0].sum())
    verify(len(bins)+inside==64**4,"unaccounted inputs")
    grouped_fail=np.bincount(owner[failure],minlength=len(rows))
    grouped_low=np.bincount(owner[low],minlength=len(rows))
    frontier=bins_to_counts(sizes,grouped_fail,grouped_low,certified)
    verify(frontier["covered"]==paired["comparison"]["refine"]["methods"]["F4"]["inputs"],
           "incorrect root verdicts")
    start=frontier["covered"]
    stages=[]

    def record(stage, windows, nonempty, pivots, inspected, gain, low_gain):
        verify(frontier["oracle"]+frontier["mixed_correct"]==int((~failure).sum()),
               "incorrect oracle decomposition")
        verify(frontier["oracle_low"]+frontier["mixed_low"]==int(low.sum()),"incorrect low split")
        verify(frontier["oracle"]>=frontier["covered"] and frontier["oracle_low"]>=frontier["covered_low"],
               "oracle exceeded")
        stages.append(dict(stage=stage, windows=windows, nonempty=nonempty, branches=pivots,
                           inspected=inspected, new_inputs=gain, new_low=low_gain, **frontier))

    record("refine",len(rows),len(rows),int(branches.sum()),len(bins),start,frontier["covered_low"])
    active=[(i,None,order[offsets[i]:offsets[i+1]],-1,False) for i in np.flatnonzero(~certified)]
    forest,roots=[],[]
    with np.load(OLD/f"extra-{seed}.npz", allow_pickle=False) as archive:
        for depth,label in enumerate(("anchor","bisect1","bisect2","bisect3","bisect4")):
            recs=archive[str(depth)]
            verify(recs.shape[1]==13 and recs.dtype==np.int64,"malformed window log")
            pointer=0
            pending=[]
            before=frontier.copy()
            for root,prior,ids,parent,inherited in active:
                expected=group_windows(rows[root],prior)
                parent_fail=int(failure[ids].sum())
                parent_low=int(low[ids].sum())
                if not inherited and len(ids)>1:
                    node=Split(len(ids),len(expected))
                    index=len(forest)
                    (roots if parent==-1 else forest[parent].children).append(index)
                    forest.append(node)
                else:
                    node=None
                    index=-1
                child_size=child_fail=child_low=0
                child_values=Counter()
                points=xyz[ids]
                for bounds in expected:
                    row=recs[pointer]
                    pointer+=1
                    verify(tuple(row[:7])==(root,*bounds),"wrong child geometry or order")
                    take=((points>=bounds[:3]) & (points<=bounds[3:])).all(axis=1)
                    members=ids[take]
                    count=len(members)
                    distinct=len(np.unique(peak[members]))
                    verify((count,distinct)==tuple(row[7:9]),"child populations or score maxima")
                    if not count:
                        continue
                    errors=int(failure[members].sum())
                    nlow=int(low[members].sum())
                    proved=inherited or int(row[12])>0
                    verify(not(proved and errors),"accepted child contains a failure")
                    if proved:
                        child_values["covered"]+=count
                        child_values["covered_low"]+=nlow
                    if not errors:
                        child_values["oracle"]+=count
                        child_values["oracle_low"]+=nlow
                    else:
                        child_values["mixed_correct"]+=count-errors
                        child_values["mixed_low"]+=nlow
                        child_values["mixed_groups"]+=int(errors<count)
                    child_values["active_groups"]+=1
                    child_size+=count
                    child_fail+=errors
                    child_low+=nlow
                    if node is not None:
                        node.branches+=distinct
                        if proved:
                            node.gain+=count
                            node.low+=nlow
                    if depth<4 and count>4 and min(row[9:])<=0:
                        pending.append((root,bounds,members,index,proved))
                verify((child_size,child_fail,child_low)==(len(ids),parent_fail,parent_low),
                       "child union mismatch")
                # The anchor predicates and complementary integer intervals are disjoint.
                if node is None and not inherited:
                    verify(child_values["covered"]==0,"singleton gain would affect the budget replay")
                frontier["active_groups"]-=1
                frontier["covered"]-=int(inherited)*len(ids)
                frontier["covered_low"]-=int(inherited)*parent_low
                if parent_fail:
                    frontier["mixed_correct"]-=len(ids)-parent_fail
                    frontier["mixed_low"]-=parent_low
                    frontier["mixed_groups"]-=int(parent_fail<len(ids))
                else:
                    frontier["oracle"]-=len(ids)
                    frontier["oracle_low"]-=parent_low
                frontier.update(child_values)
            active=pending
            verify(pointer==len(recs),"extra records")
            history=extra["levels"][depth]
            verify(frontier["covered"]==history["certified"][3] and
                   frontier["covered_low"]==sum(history["bins"][3][1:5]),"coverage mismatch")
            verify(all(frontier[k]>=before[k] for k in ("covered","covered_low","oracle","oracle_low")),
                   "nonmonotone frontier")
            record(label,pointer,int(np.count_nonzero(recs[:,7])),int(recs[:,8].sum()),
                   int(recs[:,7].sum()),frontier["covered"]-before["covered"],
                   frontier["covered_low"]-before["covered_low"])
    replay=profile(forest,roots)
    verify(replay["full_gain"]==frontier["covered"]-start,"budget tree reward")
    return dict(seed=seed,inside=inside,stages=stages,post_refine_budget=replay)


def audit():
    old=json.loads((OLD/"summary.json").read_text("utf8"))
    for name,sig in old["evidence"].items():
        verify(sha256((OLD/name).read_bytes()).hexdigest()==sig, f"changed file {name}")
    models=[summarize(seed) for seed in domains.SEEDS]
    interior=sum(m["inside"] for m in models)
    aggregate=[]
    for cells in zip(*(m["stages"] for m in models),strict=True):
        stage=cells[0]["stage"]
        sums={k:sum(c[k] for c in cells) for k in cells[0] if k!="stage"}
        aggregate.append(dict(stage=stage, full_certified=interior+sums["covered"],
                              pure_unresolved=sums["oracle"]-sums["covered"],
                              low_pure_unresolved=sums["oracle_low"]-sums["covered_low"],**sums))
    verify(aggregate[0]["full_certified"]==old["summary"]["expanded"]["all_four"],"refine summary")
    for current, prior in zip(aggregate[1:],old["additional"],strict=True):
        verify(current["full_certified"]==prior["total_inputs"][3],"extra summary")
    fixed=[]
    for cells in zip(*(m["post_refine_budget"]["budget_replay"] for m in models),strict=True):
        item=dict(per_model_budget=cells[0]["budget"],offline_optimum=sum(c["offline_optimum"] for c in cells))
        for policy in ("fifo","mass_per_window"):
            item[policy]={k:sum(c[policy][k] for c in cells) for k in cells[0][policy]}
        fixed.append(item)
    return dict(scope="Phase 3D held-in development models; no additional coverage claimed",
                unit="one submitted child window including an empty window, atomic siblings",
                history_summary_sha256=sha256((OLD/"summary.json").read_bytes()).hexdigest(),
                code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                masks_inside=interior,models=models,totals=aggregate,per_model_budget_replay=fixed)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    dest=HERE/"results"/"cost.json"
    report=audit()
    if parser.parse_args().write:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("x",encoding="utf-8",newline="\n") as stream:
            json.dump(report,stream,indent=2)
            stream.write("\n")
    else:
        verify(report==json.loads(dest.read_text("utf8")),"cost replay differs from archive")
    for item in report["totals"]+report["per_model_budget_replay"]:
        print(item)
