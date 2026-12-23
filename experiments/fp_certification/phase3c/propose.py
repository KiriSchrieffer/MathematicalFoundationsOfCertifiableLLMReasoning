"""Untrusted Phase 3C proposal search.

Only (q, m, n, S) comes from the old Cubic masks. The proposed branch minima
are heuristic. No result here is evidence of correctness until the independent
checker has rebuilt the branches, recomputed the bounds and verified all claims.
"""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path

import numpy as np


OLD = Path(__file__).resolve().parents[2] / "gross_reproduction"
ONE = 1 << 149
TICKS = 1 << 40


def historical_groups(seed):
    """Load only the candidate domain, in lexicographic (q,m,n) order."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected an integer seed")
    key = f"4-64-{seed}"
    prefix = OLD / "results" / "base" / key
    record = json.loads(prefix.with_suffix(".json").read_text("utf-8"))
    raw = prefix.with_suffix(".npz").read_bytes()
    if record["model"]["seed"] != seed or sha256(raw).hexdigest() != record["cert_sha256"]:
        raise ValueError("Wrong seed or candidate archive digest")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        packed = f["mask"]
    if packed.shape != (64, 64, 4, 8) or packed.dtype != np.uint8:
        raise ValueError("Unexpected candidate mask")
    mask = np.unpackbits(packed, axis=-1)
    groups = []
    for q, m, n in np.argwhere(mask.any(axis=-1)).tolist():
        selected = np.flatnonzero(mask[q, m, n]).tolist()
        if (q > m or (q < m and n == 3) or
                (n == 0 and selected != [m]) or (n and selected[-1] >= m)):
            raise ValueError("Invalid historical token set")
        groups.append((q, m, n, selected if n else []))
    stats = record["check"]
    if (len(groups) != stats["groups"] or
            sum(comb(3, n)*len(s)**n for _, _, n, s in groups) != stats["accepted"]):
        raise ValueError("Candidate count mismatch")
    return groups


def _project(x, w):
    """Explicit binary32 multiplies, then adds, in increasing index order."""
    y = np.zeros(x.shape[:-1] + (w.shape[1],), dtype=np.float32)
    for a in range(w.shape[0]):
        y += x[..., a, None] * w[a]
    return y


def _front(w):
    weights = {k: np.ldexp(np.asarray(w[k], dtype=np.float64), -149).astype(np.float32)
               for k in "EPQKVOU"}
    if not all(np.isfinite(matrix).all() for matrix in weights.values()):
        raise ValueError("Nonfinite parameter")
    r = weights["E"][None, :, :] + weights["P"][:, None, :]
    q = _project(r[-1], weights["Q"])
    keys = _project(r, weights["K"])
    values = _project(r, weights["V"])
    scores = np.zeros((len(q), *keys.shape[:2]), dtype=np.float32)
    for a in range(q.shape[1]):
        scores += q[:, a, None, None] * keys[None, :, :, a]
    scores /= np.sqrt(np.float32(q.shape[1]))
    return scores, r[-1].astype(float), values.astype(float), weights["O"].astype(float), weights["U"].astype(float)


def _tables(w):
    """Estimate the tight constants in PROOFS (9) and the endpoint in (11)."""
    scores, r, values, O, U = _front(w)
    k, vocab, d = values.shape
    u, eta = 2.0**-24, 2.0**-150
    A = 1 + u
    gd = A**d - 1
    td, tk = d*A**(d-1)*eta, k*A**(k-1)*eta
    # Use one conservative maximum for every branch to save proposal time.
    H = np.abs(values).max(axis=1).sum(axis=0)
    Bz = A**k * eta * H + tk
    Bo = (1 + gd) * Bz @ np.abs(O) + td
    By = A * Bo + u * np.abs(r)
    Z = np.abs(values) @ np.abs(O)
    signal = values @ O
    kappa = A**(2 + k + d) - 1
    depth = k - np.maximum(2, np.arange(1, k + 1)) + 1

    def for_label(m):
        rivals = np.arange(vocab) != m
        delta = U[:, [m]] - U[:, rivals]
        both = np.abs(U[:, [m]]) + np.abs(U[:, rivals])
        C = By @ np.abs(delta) + gd * (np.abs(r) + By) @ both + 2*td
        alpha = r @ delta - C
        beta = signal @ delta - Z @ (kappa*np.abs(delta) + gd*(1+kappa)*both)
        endpoint = np.where(alpha >= 0, 1-u, A)
        shifted = alpha[:, None, :] * endpoint[:, None, :]**depth[None, :, None]
        return shifted, beta

    return scores, for_label


def _pivot_values(prefix, last, n):
    """Discard scores below the least possible max among the forced high slots."""
    high = len(prefix) - n
    floor = max(last, np.sort(prefix[:, -1])[high-1]) if high else last
    possible = prefix if high else prefix[:, :-1]
    return np.unique(np.append(possible[possible >= floor], last if last >= floor else floor))


def _minimum(prefix, last, M, n, shifted, beta, tokens, q):
    """DP over prefix low-count and score-max hit, starting with the fixed query."""
    # exp in host binary64 then rounded to binary32 is a *proposal* only.
    # Exclude choices above M before exponentiating. They have no DP edge.
    hq = float(np.float32(np.exp(float(last - M))))
    h = np.exp(np.minimum(prefix - M, np.float32(0)).astype(float)).astype(np.float32)
    costs = h[:, :, None] * (beta[:-1, tokens] + shifted[:-1, None, :])
    states = {(0, last == M): (1, hq * (beta[-1, q] + shifted[-1]))}
    for i, (row, cost) in enumerate(zip(prefix, costs, strict=True)):
        edges = []
        if row[-1] <= M:
            edges.append((0, row[-1] == M, 1, cost[-1]))
        if n:
            for hit, mask in ((True, row[:-1] == M), (False, row[:-1] < M)):
                size = int(mask.sum())
                if size:
                    edges.append((1, hit, size, cost[:-1][mask].min(axis=0)))
        nxt = {}
        for (used, seen), (count, prior) in states.items():
            for low, hit, size, edge in edges:
                if not n - (len(prefix) - i - 1) <= used + low <= n:
                    continue
                key = used + low, seen or hit
                ways, best = count * size, prior + edge
                if key in nxt:
                    ways += nxt[key][0]
                    best = np.minimum(best, nxt[key][1])
                nxt[key] = ways, best
        states = nxt
    return states.get((n, True))


def _offer(scores, shifted, beta, q, m, n, S):
    tokens = [*S, m]
    prefix, last = scores[q, :-1][:, tokens], scores[q, -1, q]
    branches = []
    for M in _pivot_values(prefix, last, n):
        result = _minimum(prefix, last, M, n, shifted[q], beta, tokens, q)
        if result is None:
            continue
        count, estimates = result
        if not np.isfinite(estimates).all() or estimates.min() <= 1e-10:
            return None
        # Leave slack for proposal errors. The checker compares the resulting
        # dyadic lower bound against its own exact DP, without any tolerance.
        lower = [int(x) for x in np.floor(0.99 * TICKS * estimates)]
        branches.append([int(float(M)*ONE), count, lower])
    if sum(b[1] for b in branches) != comb(len(prefix), n)*len(S)**n:
        raise ValueError("Incomplete pivot partition")
    return [q, m, n, S, branches]


def propose(w, groups):
    """Generate unverified [q,m,n,S,branches] claims using integer-unit weights."""
    by_label, seen = defaultdict(list), set()
    rows = []
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        scores, for_label = _tables(w)
        vocab, k, _ = scores.shape
        for q, m, n, S in groups:
            if (not 0 <= q <= m < vocab or not 0 <= n < k - (q < m) or
                    bool(n) != bool(S) or S != sorted(set(S)) or
                    any(not 0 <= t < m for t in S) or (q, m, n) in seen):
                raise ValueError("Invalid or repeated input group")
            seen.add((q, m, n))
            by_label[m].append((q, m, n, S))
        for m, candidates in by_label.items():
            shifted, beta = for_label(m)
            for q, _, n, S in candidates:
                claim = _offer(scores, shifted, beta, q, m, n, S)
                if claim is not None:
                    rows.append(claim)
    return sorted(rows)


if __name__ == "__main__":
    from time import perf_counter
    from ..preflight import read_base, read_weights

    for seed in (123, 17194, 1951):
        start = perf_counter()
        groups = historical_groups(seed)
        rows = propose(read_weights(seed, read_base(seed)), groups)
        print(json.dumps(dict(seed=seed, candidates=len(groups), offered=len(rows),
                              branches=sum(len(r[4]) for r in rows),
                              offered_inputs=sum(b[1] for r in rows for b in r[4]),
                              seconds=perf_counter()-start)), flush=True)
