"""Post hoc low-margin diagnostics. Never include F0-selected rows as coverage.

Use the original 3C exact integer coefficients, not the projected C++ tables.
For fixed x and j evaluate the minimum signal, maximum loss, joint minimum
and actual-denominator minimum analytically. Recompute all rivals of all
selected inputs and aggregate one complete non-singleton refinement cell.
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import Kernel, OLD, dot, load_official, require
from . import layout
from .domains import SEEDS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SPECIAL = 9614
ONE = fp.ONE


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


class Exact:
    def __init__(self, w):
        self.w = w
        self.k = Kernel(w)
        self.unit = self.k.coeff[0]*ONE**3 << self.k.shift
        self.vo = [[fp.linear(fp.add(e, pos), w["V"]) for e in w["E"]] for pos in w["P"]]
        self.res = lru_cache(maxsize=512)(self._res)
        self.slot = lru_cache(maxsize=2048)(self._slot)

    def _res(self, q, m):
        k = self.k
        answer = []
        for j, (delta, _, _) in enumerate(k.direction(m)):
            a = k.coeff[0]*dot(k.r[q], delta)
            row = k.alpha(q, m)
            alpha, rem = divmod(row[0][j], k.ends[0][int(row[0][j] < 0)])
            require(not rem and alpha <= a, "residual coefficient")
            answer.append((a, a-alpha, alpha))
        return answer

    def _slot(self, i, t, m):
        k = self.k
        beta = k.beta(m, i, t)
        out = []
        for j, (delta, _, _) in enumerate(k.direction(m)):
            b = k.coeff[4]*dot(k.vo[i][t], delta) << k.shift
            require(b >= beta[j], "negative local penalty")
            out.append((b, b-beta[j]))
        return out

    def evaluate(self, x):
        k, w = self.k, self.w
        m, q = max(x), x[-1]
        scores = [k.scores[q][i][t] for i,t in enumerate(x)]
        M = max(scores)
        h = [fp.exp_neg(fp.rn(s-M)) for s in scores]
        D = 0
        for e in h:
            D = fp.rn(D+e)
        p = [fp.rn(e*ONE, D) for e in h]
        z = fp.linear(p, [self.vo[i][t] for i,t in enumerate(x)])
        logits = fp.linear(fp.add(k.r[q], fp.linear(z, w["O"])), w["U"])
        # Lower and upper relaxed denominators in units 1/(ONE*2^shift).
        lo, hi = [dot(h, term) for term in zip(*k.ends, strict=True)]
        actual = D << k.shift
        require(ONE <= D <= 4*ONE and lo <= actual <= hi, "denominator")
        rows = [self.slot(i,t,m) for i,t in enumerate(x)]
        per_j = {}
        for off, (a, C, alpha) in enumerate(self.res(q,m)):
            j = off + int(off >= m)
            B = sum(e*row[off][0] for e,row in zip(h,rows,strict=True))
            E = sum(e*row[off][1] for e,row in zip(h,rows,strict=True))
            g = (lo if a>=0 else hi)*a + B
            loss = hi*C + E
            pivot = lo if alpha>=0 else hi
            joint_signal = pivot*a+B
            joint_error = pivot*C+E
            f4 = joint_signal-joint_error
            exact_d = actual*alpha + B-E
            margin = logits[m] - logits[j]
            require((g-loss <= f4 <= exact_d) and
                    exact_d*ONE**2 <= margin*D*self.unit, "margin chain")
            per_j[j] = (g, loss, f4, exact_d, joint_signal, joint_error, margin)
        strict_rival = min(per_j, key=lambda j: per_j[j][6])
        j3 = min(per_j, key=lambda j: per_j[j][0]-per_j[j][1])
        j4 = min(per_j, key=lambda j: per_j[j][2])
        f3 = per_j[j3][0]-per_j[j3][1]
        f4 = per_j[j4][2]
        exact = min(t[3] for t in per_j.values())
        return dict(x=x, M=M, D=D, rival=strict_rival, gap=per_j[strict_rival][6],
                    F3=f3, F4=f4, j3=j3, j4=j4, D_exact=exact, per_j=per_j)


def summary(rows):
    return dict(inputs=len(rows), F0_positive=sum(r["gap"]>0 for r in rows),
                F3_pass=sum(r["F3"]>0 for r in rows), F4_pass=sum(r["F4"]>0 for r in rows),
                exact_D_pass=sum(r["D_exact"]>0 for r in rows),
                F4_tighter=sum(r["F4"]>r["F3"] for r in rows),
                F4_only=sum(r["F3"]<=0<r["F4"] for r in rows),
                exact_D_only=sum(r["F4"]<=0<r["D_exact"] for r in rows))


def witness(r, j, unit):
    g,e,f4,ad,gs,es,margin = r["per_j"][j]
    return dict(x=r["x"], target=max(r["x"]), competitor=j,
                F0_worst_rival=r["rival"], F0_gap=str(Fraction(r["gap"],ONE)),
                F0_gap_decimal=r["gap"]/ONE, F0_vs_j=str(Fraction(margin,ONE)),
                M=str(Fraction(r["M"],ONE)), D=str(Fraction(r["D"],ONE)),
                F3_min_signal=g/unit, F3_max_loss=e/unit, F3_bound=(g-e)/unit,
                F4_signal=gs/unit, F4_loss=es/unit, F4_bound=f4/unit,
                exact_D_bound=ad/unit, integer_numerators=dict(g=g,e=e,F4=f4,D_exact=ad,
                                                               F4_signal=gs,F4_loss=es))


def special(model, outside_ids):
    key = layout.rows(123, "refine")[SPECIAL]
    q,m,n,S,mode,cut,pattern = key
    require((q,m,n,mode,cut,pattern)==(20,23,2,1,22,3) and S==list(range(20)), "unexpected cell")
    inputs = [(a,b,m,q) for a in range(cut+1) for b in range(cut+1) if max(a,b)==cut]
    ids = [int(np.ravel_multi_index(x, (64,)*4)) for x in inputs]
    require(len(inputs)==layout.cardinality(key)==45 and np.isin(ids,outside_ids).all(), "group size")
    rows = [model.evaluate(x) for x in inputs]
    require(len({r["M"] for r in rows})==1, "more than one score maximum")
    def best(j):
        g = min(rows,key=lambda r:r["per_j"][j][0])
        e = max(rows,key=lambda r:r["per_j"][j][1])
        f = min(rows,key=lambda r:r["per_j"][j][2])
        return g["per_j"][j][0]-e["per_j"][j][1], f["per_j"][j][2], g,e,f
    rivals = {j:best(j) for j in rows[0]["per_j"]}
    j3, j4 = [min(rivals,key=lambda j:rivals[j][i]) for i in (0,1)]
    f3,_,g,e,_ = rivals[j3]
    _,f4,_,_,f = rivals[j4]
    gap = min(rows,key=lambda r:r["gap"])
    unit = model.unit
    with np.load(RESULTS/"groups-123.npz",allow_pickle=False) as saved:
        ticks = {f"F{i}":int(saved[f"refineF{i}"][SPECIAL]) for i in range(1,5)}
    for name,val in (("F3",f3),("F4",f4)):
        require(0 <= (val << 40)//unit - ticks[name] <= 133, "projection check")
    return dict(refine_index_zero_based=SPECIAL, group=key, branches=1, summary=summary(rows),
                ticks_40=ticks, F3_min=(f3/unit), F4_min=(f4/unit),
                F3_signal_witness=witness(g,j3,unit), F3_loss_witness=witness(e,j3,unit),
                F4_witness=witness(f,j4,unit), F0_min_witness=witness(gap,gap["rival"],unit),
                F4_failed_inputs=[r["x"] for r in rows if r["F4"]<=0],
                raw_rows=[compact(r,unit) for r in rows])


def compact(r,unit):
    return [*r["x"], r["rival"], str(Fraction(r["gap"],ONE)), r["j3"], r["j4"],
            *((r[key]<<80)//unit for key in ("F3","F4","D_exact")),
            int(r["F4"]>r["F3"])]


def run(seed):
    meta = read(RESULTS/f"margins-{seed}.json")
    archive = RESULTS/f"margins-{seed}.npz"
    require(meta["seed"]==seed and digest(archive)==meta["bins_sha256"], "margin file mismatch")
    require(meta["model_sha256"]==digest(OLD/f"models/4-64-{seed}.npz"), "model mismatch")
    with np.load(archive,allow_pickle=False) as tab:
        ids,bins = tab["ids"],tab["bins"]
    keep = (bins>0) & (bins<=4)
    require(keep.sum()==sum(meta["outside"]["counts"][1:5]), "near population")
    selected = [(tuple(map(int,np.unravel_index(ind,(64,)*4))),int(idx))
                for ind,idx in zip(ids[keep],bins[keep],strict=True)]
    selected.sort(key=lambda pair:(max(pair[0]),pair[0][-1],pair[0]))
    model = Exact(load_official(seed))
    rows = []
    for x,idx in selected:
        rec = model.evaluate(x)
        require(rec["gap"]>0 and idx==1+sum(rec["gap"]*s>ONE for s in (10**5,10**4,10**3,10**2)),
                "F0 bin")
        rec["bin"] = idx
        rows.append(rec)
    records = dict(seed=seed, model_sha256=meta["model_sha256"], bins_sha256=meta["bins_sha256"],
                   witness_denominator=model.unit, summary=summary(rows),
                   by_bin={b:summary([r for r in rows if r["bin"]==b]) for b in range(1,5)},
                   min_F0=witness(min(rows,key=lambda r:r["gap"]),
                                  min(rows,key=lambda r:r["gap"])["rival"],model.unit),
                   raw_rows=[compact(r, model.unit) for r in rows])
    if seed==123:
        records["special"] = special(model, ids)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS/"near.json")
    dest = parser.parse_args().output
    require(not dest.exists(), "choose a new path")
    paths = ["near.py","layout.py","domains.py","../phase3c/checker.py","../phase3c/arithmetic.py",
             "../phase3c/propose.py","results/groups-123.npz"]
    report = dict(scope="Post hoc F0 outside positives in (0, 0.01]. Not certified coverage.",
                  orientation="F3 and F4 weighted minima per singleton, exact 3C rational coefficients.",
                  raw_columns=["x0","x1","x2","x3","F0_rival","F0_gap","F3_rival","F4_rival",
                               "F3_floor80","F4_floor80","actual_D_floor80","strict_tightening"],
                  sources={f:digest(HERE/f) for f in paths}, models=[])
    total = Counter()
    for seed in SEEDS:
        data = run(seed)
        total.update(data["summary"])
        print(seed, data["summary"], flush=True)
        report["models"].append(data)
    require(total["inputs"]==2346,"expected F0 population")
    report["total"]=dict(total)
    print(report["total"])
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
