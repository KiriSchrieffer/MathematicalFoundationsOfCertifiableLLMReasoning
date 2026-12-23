"""Post hoc membership, paired coverage and F0 ceilings. No calls from the certifier."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..phase3c import arithmetic, checker
from . import layout
from .margins import UPPER


ROOT = Path(__file__).resolve().parent / "results"
KEYS = 64*64*4


def check(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def _key(g):
    q, m, n = g[:3]
    return (q*64 + m)*4 + n


def _subkey(g):
    return (8*(_key(g)*65 + g[5]+1) + g[6])


def _hist(index, bins, length):
    valid = index >= 0
    return np.bincount(index[valid]*8 + bins[valid], minlength=8*length).reshape(length, 8)


def _census(seed):
    # The NPZ has every outside ID. Check it against raw mask membership,
    # the combinatorial complement size and the independent F0 failure file.
    path = ROOT/f"margins-{seed}.npz"
    report = json.loads(path.with_suffix(".json").read_text("utf8"))
    check(sha256(path.read_bytes()).hexdigest() == report["bins_sha256"], "margin file digest")
    check(report["seed"] == seed and report["upper_inclusive"] == [*UPPER, "+infinity"],
          "margin metadata")
    with np.load(path, allow_pickle=False) as tab:
        ids, bins = tab["ids"], tab["bins"]
    check(ids.dtype == np.uint32 and bins.dtype == np.uint8 and ids.shape == bins.shape
          and ids.ndim == 1 and ids[-1] < 64**4 and np.all(ids[1:] > ids[:-1]), "outside IDs")
    check(np.bincount(bins, minlength=8).tolist() == report["outside"]["counts"], "margin census")
    failures = ROOT.parents[1] / "phase3c" / "results" / f"failed-{seed}.npy"
    check(sha256(failures.read_bytes()).hexdigest() == report["failure_sha256"] and
          np.array_equal(ids[bins == 0], np.load(failures, allow_pickle=False)), "F0 failure IDs")

    a,b,c,q = (x.astype(np.int32) for x in np.unravel_index(ids, (64,)*4))
    m = np.maximum.reduce((a,b,c,q))
    n = (a<m).astype(np.int32) + (b<m) + (c<m)
    key = (q*64 + m)*4 + n
    pattern = (a<m) + 2*(b<m) + 4*(c<m)
    cut = np.maximum.reduce([np.where(t<m,t,-1) for t in (a,b,c)])
    subkey = (key*65+cut+1)*8+pattern
    inner = np.zeros((KEYS,8), dtype=np.int64)
    mask = np.zeros((KEYS,64), dtype=bool)
    inside = layout.rows(seed, "in")
    for g in inside:
        mask[_key(g), g[3] or [g[1]]] = True
        inner[_key(g), 7] = layout.cardinality(g)
    member = (n != 0) | mask[key,m]
    for x in (a,b,c):
        member &= (x == m) | mask[key,x]
    check(not member.any() and inner.sum()+len(ids) == 64**4, "Cubic complement mismatch")

    # The archived interior histogram has support only in bins 6 and 7. On
    # these three seeds all bin-6 IDs can be found among singleton prefixes.
    # Recover their IDs by exact integer replay until the archived count is
    # exhausted. Refuse to extrapolate if these witnesses are insufficient.
    w = checker.load_official(seed)
    remaining = report["inside"]["counts"][6]
    for g in sorted((g for g in inside if not g[2]), key=lambda g: (g[1],g[0])):
        if not remaining:
            break
        q, m = g[:2]
        y = arithmetic.forward(w, [m,m,m,q])
        diff = Fraction(y.pop(m) - max(y), arithmetic.ONE)
        check(diff > Fraction(1,10), "unexpected interior margin")
        if diff <= 1:
            inner[_key(g), 6:] = [1,0]
            remaining -= 1
    check(not remaining and inner.sum(axis=0).tolist() == report["inside"]["counts"],
          "incomplete interior witnesses")
    return inner, key, subkey, bins


def _group_check(seed, name, groups, verdicts):
    def normalized(g):
        q,m,n,S,mode,cut,pattern = g
        return q,m,n,tuple(S),mode,cut,pattern
    expected = set(map(normalized,layout.rows(seed,name)))
    got = set(map(normalized,groups))
    check(len(got)==len(groups) and (got == expected if name != "refine" else got <= expected),
          f"{name}: omitted, duplicate or invalid groups")
    flags = {}
    for method, values in verdicts.items():
        check(method in ("R","F1","F2","F3","F4"), "invalid method")
        a = np.asarray(values)
        check(a.shape == (len(groups),) and np.isin(a, (-1,0,1) if method=="R" else (0,1)).all(),
              "verdict vector")
        flags[method] = a == 1
    return flags


def _paired(gain, loss):
    return dict(gained_inputs=int(gain.sum()), lost_inputs=int(loss.sum()),
                net_inputs=int(gain.sum()-loss.sum()), gained_bins=gain.tolist(), lost_bins=loss.tolist())


def _summary(counts, flags):
    def bins(selection):
        return counts[selection].sum(axis=0)
    pure = counts[:,0] == 0
    hist = counts.sum(axis=0)
    result = dict(groups=len(counts), inputs=int(hist.sum()), bins=hist.tolist(),
                  f0_correct=int(hist[1:].sum()), f0_failures=int(hist[0]),
                  f0_pure_ceiling=int(bins(pure).sum()), pure_bins=bins(pure).tolist(),
                  f0_pure_groups=int(pure.sum()), methods={}, pairs={})
    for name, ok in flags.items():
        covered = bins(ok)
        check(name == "R" or not covered[0], f"Invalid {name}: {covered[0]} F0 failures accepted")
        method = dict(groups=int(ok.sum()), inputs=int(covered.sum()), accepted_bins=covered.tolist(),
                      f0_failure_overlap=int(covered[0]))
        if "R" in flags and name != "R":
            real = flags["R"]
            common = int(bins(real & ok).sum())
            total = int(bins(real).sum())
            method.update(real_overlap=common, real_missed=total-common,
                          real_excess=int(covered.sum())-common, retention=common/total if total else None)
        result["methods"][name] = method
        if "F4" in flags and name not in ("F4","R"):
            better, worse = flags["F4"] & ~ok, ~flags["F4"] & ok
            result["pairs"][f"F4_vs_{name}"] = dict(
                gained_groups=int(better.sum()), lost_groups=int(worse.sum()),
                **_paired(bins(better), bins(worse)))
    return result


def analyse(seed, outcomes):
    """Map each partition name to (groups, {method: group acceptance flags}).

    Bins use exact decimal boundaries in UPPER. R may be supplied as signed
    verdicts (-1/0/1), of which only +1 is accepted. R is never judged by F0.
    """
    inner, key, subkey, bins = _census(seed)
    outside = _hist(key,bins,KEYS)
    result = dict(seed=seed, bin_upper_inclusive=[*UPPER, "+infinity"])
    saved, owners = {}, {}
    for name, (groups, verdicts) in outcomes.items():
        check(name in ("in","out","full","refine"), "unknown partition")
        flags = _group_check(seed, name, groups, verdicts)
        indices = np.array([(_subkey if name=="refine" else _key)(g) for g in groups], dtype=np.int32)
        if name in ("out", "refine"):
            lookup = np.full(KEYS*65*8 if name=="refine" else KEYS, -1, dtype=np.int32)
            lookup[indices] = np.arange(len(groups),dtype=np.int32)
            owners[name] = lookup[subkey if name=="refine" else key]
            counts = _hist(owners[name],bins,len(groups))
            if name == "out":
                check((owners[name]>=0).all(), "unassigned outside IDs")
        else:
            counts = (inner if name=="in" else inner+outside)[indices]
        check(np.array_equal(counts.sum(axis=1),[layout.cardinality(g) for g in groups]),
              f"{name}: incorrect membership count")
        result[name] = _summary(counts, flags)
        if name == "refine":
            result[name]["omitted_inputs"] = int((owners[name]<0).sum())
        saved[name] = counts, flags
    for external, label in (("out","combined"), ("refine","expanded")):
        if "in" in saved and external in saved:
            a, af = saved["in"]
            b, bf = saved[external]
            result[label] = _summary(np.vstack((a,b)), {m:np.r_[af[m],bf[m]] for m in af if m in bf})
    if "out" in saved and "refine" in saved:
        result["refinement_vs_out"] = {}
        for method, base in saved["out"][1].items():
            if method not in saved["refine"][1]:
                continue
            old = base[owners["out"]]
            new = np.r_[saved["refine"][1][method], False][owners["refine"]]
            gain, loss = (np.bincount(bins[idx],minlength=8) for idx in (new & ~old, old & ~new))
            result["refinement_vs_out"][method] = _paired(gain, loss)
    return result
