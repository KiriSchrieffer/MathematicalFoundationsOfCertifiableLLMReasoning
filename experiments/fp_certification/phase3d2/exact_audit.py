"""Post hoc, all half-ULP calls in both ledgers. No search or new coverage.

Reconstruct exact F4 with the unprojected Phase 3C integer kernel. Test
every inequality, including rejected claims, against both graph simulators.
Input counts below distinguish visits, unique tuples, and depth-4 net gains.
"""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .. import preflight
from ..phase3c import arithmetic as fp
from ..phase3c.checker import Kernel, load_official, require
from .experiment import POLICIES, ROOT, SEEDS, digest, wire
from .half import Bound


I = fp.ONE
METHODS = ("uniform", "coupled", "ranged", "weighted")
ARCHIVE = ROOT / "results"


class Model:
    def __init__(self, w):
        self.w = w
        self.sha = sha256(wire(w)).hexdigest()
        self.kernel = Kernel(w)
        self.bound = Bound(w)
        self.unit = 1 << (self.kernel.drop+40)
        self.forward = lru_cache(maxsize=None)(self._forward)
        self.edge = lru_cache(maxsize=8192)(self._edge)

    def _forward(self, x):
        actual = fp.forward(self.w,x)
        require(actual == preflight.forward(self.w,x), f"forward disagreement {x}")
        return actual

    def _edge(self, q, m, M, i, t):
        k = self.kernel
        h = preflight.exp_negative(preflight.rn(k.scores[q][i][t]-M))
        values = [h*(a+b) for a,b in zip(k.alpha(q,m)[i], k.beta(m,i,t), strict=True)]
        return h, values

    def exact(self, opts):
        """For each rival, take the exact minimum independently on each axis."""
        q, m = opts[-1][0], max(map(max,opts))
        require(len(opts[-1])==1 and max(map(min,opts))==m, "query/label")
        scores = [[row[t] for t in axis] for row,axis in zip(self.kernel.scores[q],opts,strict=True)]
        M = max(map(max,scores))
        require(max(map(min,scores))==M, "maximum score not fixed")
        values = [0]*(len(self.w["E"])-1)
        for i,axis in enumerate(opts):
            costs = [self.edge(q,m,M,i,t)[1] for t in axis]
            values = [v+min(col) for v,col in zip(values,zip(*costs,strict=True),strict=True)]
        return m, M, {j+int(j>=m):x for j,x in enumerate(values)}


def check_claim(model, row, evidence):
    _,_,axes,base,passed,count,ticks,_ = row
    m, M, exact = model.exact(axes)
    least = min(exact.values())
    # Projection is downward. The conservative 3D bound is 2112 ticks of 2^-44.
    gap = (least << 44) - ticks*model.unit
    require(0<=gap<=2112*model.unit, "44-bit projection discrepancy")
    rivals = [e["rival"] for e in evidence]
    require(base==0 and rivals and len(rivals)==len(set(rivals)), "invalid proof call")
    require(all(v>0 or j in rivals for j,v in exact.items()), "uncovered rival")
    require(model.bound.prove(axes,rivals) == evidence, "stored evidence differs")
    flags = {name:all(e[name]>0 for e in evidence) for name in METHODS}
    require(flags["weighted"]==bool(passed), "combined decision mismatch")
    items = list(product(*axes))
    require(len(items)==count, "wrong cardinality")
    for x in items:
        y = model.forward(x)
        edges = [model.edge(x[-1],m,M,i,t) for i,t in enumerate(x)]
        D = preflight.total([h for h,_ in edges])
        require(I<=D<=4*I, "denominator")
        for j,bound in exact.items():
            idx = j-int(j>m)
            actual = (y[m]-y[j])*D
            point = sum(costs[idx] for _,costs in edges)
            require(bound<=point and point*I*I<=actual*model.unit, "exact F4 envelope")
        for e in evidence:
            rival = e["rival"]
            delta = y[m]-y[rival]
            require(e["weighted"]==max(e[n] for n in METHODS[:3]), "weighted max")
            require(all(e[n]*I*I <= (delta*D << 40) for n in METHODS), "weighted overstatement")
            require(e["lower"]*I <= delta << 40, "unweighted overstatement")
        require(not passed or all(y[m]>v for j,v in enumerate(y) if j!=m), "false acceptance")
    return flags, items, least, gap//model.unit


def audit_policy(seed,policy,model,receipt):
    path = ARCHIVE/f"{policy}-{seed}.json.gz"
    raw = gzip.decompress(path.read_bytes())
    sign = sha256(raw).hexdigest()
    require(sign==receipt["raw_digest"], "ledger digest")
    data = json.loads(raw)
    require(data["seed"]==seed and data["policy"]==policy and data["model_sha256"]==model.sha,
            "ledger identity")
    records = data["records"]
    indices = [i for i,_ in data["proofs"]]
    require(indices==sorted(set(indices)) and all(0<=i<len(records) for i in indices), "proof indices")
    calls=set(indices)
    require(all(i in calls for i,r in enumerate(records) if r[4] and not r[3]), "missing proof")
    require(len(indices)==sum(r["half_calls"] for r in receipt["timings"]), "call count mismatch")
    owners = {n:{} for n in METHODS}
    direct = {n:Counter() for n in METHODS}
    touched = set()
    detailed = []
    max_gap = 0
    visits = declarations = pairs = 0
    for i,proof in data["proofs"]:
        row = records[i]
        flags,items,minimum,gap = check_claim(model,row,proof)
        require(minimum<=0, f"F4 projection-only miss in {seed}/{policy}/{i}")
        max_gap = max(max_gap,gap)
        visits += len(items)
        declarations += len(proof)
        pairs += len(items)*len(proof)
        touched.update(items)
        for name,ok in flags.items():
            if ok:
                direct[name].update(groups=1,visits=len(items),multi_groups=int(len(items)>1),
                                    multi_visits=len(items) if len(items)>1 else 0)
                for x in items:
                    owners[name].setdefault(x,i)
        detailed.append(dict(index=i,depth=row[1],size=len(items),rivals=[e["rival"] for e in proof],
                             F4_exact_sign=(minimum>0)-(minimum<0),F4_floor80=(minimum<<80)//model.unit,
                             passes=flags))

    # Inspect every ancestor and descendant that intersects a potential gain.
    # A narrower F4 child can erase the net gain of an earlier half-ULP proof.
    possible = set(owners["weighted"])
    later_base = set()
    paths = 0
    for row in records:
        crossed = possible.intersection(product(*row[2]))
        if not crossed:
            continue
        paths += 1
        minimum = min(model.exact(row[2])[2].values())
        require((minimum>0)==bool(row[3]), "projection-only difference on gain path")
        if minimum>0:
            later_base.update(crossed)
    final = {n:set(owners[n])-later_base for n in METHODS}
    combined = final["weighted"]
    methods = {}
    for name,credit in final.items():
        source = {owners[name][x] for x in credit}
        singles = sum(records[i][5]==1 for i in source)
        methods[name]=dict(direct=dict(direct[name]), unique=len(owners[name]), net=len(credit),
                           net_origin_groups=len(source), net_multi_groups=len(source)-singles,
                           net_multi_inputs=len(credit)-singles, net_single_inputs=singles,
                           lost_vs_combined=len(combined-credit))
    net = methods["weighted"]
    official = receipt["audit"]["levels"][-1]
    require((net["net"],net["net_multi_groups"],net["net_multi_inputs"])==
            (official["gain"],official["gain_multi_groups"],official["gain_multi"]),
            "net membership mismatch")
    return dict(ledger_sha256=sign,proof_calls=len(indices),rival_claims=declarations,visits=visits,
                distinct_inputs=len(touched),rival_visits=pairs,exact_F4_rival_visits=63*visits,
                max_projected_gap_floor44=max_gap, additional_path_cells=paths,projection_only=0,
                exact_F4_nonpositive=len(indices), methods=methods,
                mixing_only_net=len(combined.difference(*[final[n] for n in METHODS[:3]])),
                per_call=detailed), touched, combined


def run():
    output = dict(scope="Post hoc per-claim validation only. Repeated visits are not independent inputs.",
                  rerun="python -B -m experiments.fp_certification.phase3d2.exact_audit --output FRESH.json",
                  sources=digest(),
                  models=[])
    output["sources"].update(digest(("exact_audit.py","../preflight.py")))
    totals=Counter()
    for seed in SEEDS:
        receipt = json.loads((ARCHIVE/f"pilot-{seed}.json").read_bytes())
        require(receipt["sources"]==digest() and receipt["seed"]==seed, "source or seed mismatch")
        model = Model(load_official(seed))
        require(receipt["model_sha256"]==model.sha, "model digest")
        policies = {}
        inputs, gains = set(), {}
        for policy in POLICIES:
            report, seen, net = audit_policy(seed,policy,model,receipt["policies"][policy])
            policies[policy]=report
            inputs.update(seen)
            gains[policy]=net
            totals.update({n:report[n] for n in ("proof_calls","rival_claims","visits","rival_visits",
                                                "exact_F4_rival_visits","projection_only")})
            print(seed,policy,report["proof_calls"],report["methods"]["weighted"],flush=True)
        output["models"].append(dict(seed=seed,model_sha256=model.sha,policies=policies,
                                     dual_forward_inputs=len(inputs),
                                     common_gains=len(set.intersection(*gains.values()))))
        totals.update(dual_forward_inputs=len(inputs),dual_forward_logits=64*len(inputs))
    output["totals"]=dict(totals)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ARCHIVE/"exact_audit.json")
    args=parser.parse_args()
    require(not args.output.exists(),"choose a new destination")
    result=run()
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["totals"])
