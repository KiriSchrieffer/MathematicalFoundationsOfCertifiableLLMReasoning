"""Recover the phase 3D residual set without opening F0 predictions or margins.

Each window belongs to a disjoint refine row. A positive score at *any*
ancestor covers the window, even if another method caused further splits.
Bounds and scores are kept exactly as in the archived 3D integer ledger.
"""
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path

import numpy as np

from experiments.fp_certification.phase3d import layout


D = Path(layout.__file__).resolve().parent
RESULTS = D / "results"
# Pin the two manifests themselves. Only the layout, sources and NPZ signatures
# are used from them, never the post-hoc F0 statistics.
MANIFESTS = {
    123: ("046e0c5cc80074ae475ddfbb77e9cbd731be18647e4ebf9666a793086e69a3f9",
          "558524609aa6a7b18ab41810ccbcb72d95543eaac65ff4d9f50c00a245418d10"),
    17194: ("ed20aff1302390b0615fa607083918765123ba343901649e7617b573cf224603",
            "4b54ba5a4597500808a095ec394ced7abf2ac29cb6c9235b9d4b96426374cb4d"),
    1951: ("c0365ac3c6d864f700945da876557f5ba8fc4719426e6ea092b8f0f5c40aac4e",
           "2abdcccfa4c59d36fba0d25bebedf2c0ff3b506edff10556951942f2672a7a16"),
}


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _read(path, expected):
    data = path.read_bytes()
    _require(sha256(data).hexdigest() == expected, f"digest mismatch for {path}")
    return data


def _first(axes, low, hit):
    """Partition by the first low slot satisfying hit."""
    remaining = axes.copy()
    for i in low:
        yes = [t for t in remaining[i] if hit(t)]
        if yes:
            cell = remaining.copy()
            cell[i] = yes
            yield cell
        remaining[i] = [t for t in remaining[i] if not hit(t)]
        if not remaining[i]:
            return


def boxes(g, lo, hi):
    """Disjoint four-axis products for an inclusive window within refine row g.

    The prefix slot reaching cut and the slot outside S need not coincide.
    The last token [q] participates in neither condition, even when q < m.
    """
    q, m, n, S, mode, cut, pattern = g
    _require(len(lo) == len(hi) == 3 and 0 <= pattern < 8 and
             pattern.bit_count() == n and 0 <= q <= m < 64 and
             n <= 3 - (q < m) and mode == int(n > 0) and
             (0 <= cut < m if n else cut == -1), "bad refine row")
    if not n:
        return [[[m], [m], [m], [q]]] if all(lo[i] <= m <= hi[i] for i in range(3)) else []
    low = [i for i in range(3) if pattern >> i & 1]
    axes = []
    for i in range(3):
        if i in low:
            axis = list(range(max(0, lo[i]), min(cut, hi[i])+1))
        else:
            axis = [m] if lo[i] <= m <= hi[i] else []
        if not axis:
            return []
        axes.append(axis)
    allowed = set(S)
    return [cell + [[q]] for fixed in _first(axes, low, lambda t: t == cut)
            for cell in _first(fixed, low, lambda t: t not in allowed)]


def _roots(groups, scores):
    for index, (g, score) in enumerate(zip(groups, scores, strict=True)):
        if score > 0:
            continue
        _, m, n, _, _, cut, pattern = g
        if not n:
            yield index, [m]*3, [m]*3, False
            continue
        low = [i for i in range(3) if pattern >> i & 1]
        for anchor in low:
            lo = [m if i not in low else cut if i == anchor else 0 for i in range(3)]
            hi = [m if i not in low else cut - (i < anchor) for i in range(3)]
            if min(hi) >= 0:
                yield index, lo, hi, False


def _children(index, lo, hi, covered):
    axis = max(range(3), key=lambda j: hi[j]-lo[j])
    _require(hi[axis] > lo[axis], "unsplittable node")
    middle = (hi[axis]+lo[axis])//2
    upper, lower = hi.copy(), lo.copy()
    upper[axis], lower[axis] = middle, middle+1
    return [(index, lo, upper, covered), (index, lower, hi, covered)]


def _recover(groups, initial, ledger):
    pending = list(_roots(groups, initial))
    mass = sum(layout.cardinality(g) for g, s in zip(groups, initial, strict=True) if s <= 0)
    expected = mass
    residual = []
    terminal = 0
    _require(set(ledger.files) == set("01234"), "incomplete ledger")
    for depth in range(5):
        mat = ledger[str(depth)]
        _require(mat.shape == (len(pending), 13) and mat.dtype == np.int64, "ledger shape")
        following = []
        total = next_total = 0
        for (i, lo, hi, inherited), row in zip(pending, mat.tolist(), strict=True):
            _require(row[:7] == [i,*lo,*hi], "invalid split geometry")
            count, branches, *scores = row[7:]
            actual = sum(prod(map(len, cell)) for cell in boxes(groups[i], lo, hi))
            _require(count == actual and 0 <= branches <= count and
                     bool(count) == bool(branches), "invalid cell count")
            _require(scores[-1] >= scores[-2], "F4 below F3")
            total += count
            covered = inherited or scores[-1] > 0
            if depth < 4 and count > 4 and min(scores) <= 0:
                following.extend(_children(i, lo, hi, covered))
                next_total += count
            else:
                terminal += count
                if count and not covered:
                    residual.append((groups[i], lo, hi, count, depth, scores[-1]))
        _require(total == expected, "missing child population")
        pending, expected = following, next_total
    _require(not pending and terminal == mass, "leaf census")
    return residual


def leaves(seed):
    """Return (g, lo, hi, count, depth, F4 ticks) for every nonempty unresolved leaf.

    Stable order is breadth first, with ties resolved by the original ledger.
    lo and hi are inclusive bounds on the first three positions. F4 ticks
    are signed integers in units of 2^-40. A failed check aborts the entire call.
    """
    _require(type(seed) is int and seed in MANIFESTS, "unknown development seed")
    a, b = MANIFESTS[seed]
    paired = json.loads(_read(RESULTS/f"paired-{seed}.json", a))
    extra = json.loads(_read(RESULTS/f"extra-{seed}.json", b))
    _require(paired["seed"] == extra["seed"] == seed, "seed mismatch")
    for versions in (paired["sources"], extra["source"]):
        for name, signature in versions.items():
            _read(D/name, signature)
    raw = _read(RESULTS/f"groups-{seed}.npz", paired["npz_sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        population = 0
        for part in ("in", "refine"):
            groups = layout.rows(seed, part)
            key = json.dumps(groups, separators=(",", ":")).encode("ascii")
            _require(sha256(key).hexdigest() == paired["results"][part]["layout_sha256"],
                     "layout mismatch")
            sizes = [layout.cardinality(g) for g in groups]
            _require(np.array_equal(data[part+"pop"][:,0], sizes), "parent counts")
            population += sum(sizes)
        _require(population == 64**4 and (data["inF4"] > 0).all(), "interior incomplete")
        initial = data["refineF4"]
        _require(all(np.array_equal(initial > 0, data["refineF"+str(f)] > 0)
                     for f in (1,2,3)), "expected common initial decisions")
    payload = _read(RESULTS/f"extra-{seed}.npz", extra["ledger_sha256"])
    with np.load(BytesIO(payload), allow_pickle=False) as ledger:
        return _recover(groups, initial.tolist(), ledger)


if __name__ == "__main__":
    for seed in MANIFESTS:
        cells = leaves(seed)
        products = [b for g,l,h,*_ in cells for b in boxes(g,l,h)]
        print(seed, "leaves", len(cells), "boxes", len(products),
              "inputs", sum(r[3] for r in cells), "largest box", max(prod(map(len,b)) for b in products))
