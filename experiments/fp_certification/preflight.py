"""Planning probes only. Python 3.12 and NumPy. No model training or group proofs.

Represent finite binary32 values by integer multiples of 2**-149. Identify
signed zeros, which this graph cannot distinguish. NumPy only reads archives.
"""
import hashlib
import json
from fractions import Fraction
from itertools import combinations
from math import comb, isqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "gross_reproduction"
ONE = 1 << 149
MAX = ((1 << 24) - 1) << 253


def rn(num, den=1):
    """Round a rational number of units to binary32, ties to even."""
    if den <= 0:
        raise ValueError("Expected a positive denominator")
    n = abs(num)
    e = max(0, n.bit_length() - den.bit_length())
    e -= n < (den << e)
    shift = max(0, e - 23)
    grid = den << shift
    q, r = divmod(n, grid)
    q += (2 * r > grid or (2 * r == grid and q % 2 == 1))
    value = q << shift
    if value > MAX:
        raise OverflowError("binary32 overflow")
    return -value if num < 0 else value


def sqrt_int(x):
    """Correctly round sqrt(x) for a positive integer head dimension."""
    if x <= 0:
        raise ValueError(x)
    n = x * ONE**2
    shift = max(0, isqrt(n).bit_length() - 24)
    q = isqrt(n) >> shift
    mid = ((2 * q + 1) << shift) ** 2
    q += (4 * n > mid or (4 * n == mid and q % 2 == 1))
    return rn(q << shift)


def exp_bounds(x, terms=48, bits=256):
    """Enclose exp(x) for a nonpositive Fraction by rational endpoints."""
    if x > 0 or terms % 2:
        raise ValueError("Expected a nonpositive argument and an even truncation")
    if x <= -150:
        return Fraction(0), Fraction(1, 2**150)
    y = x / 512
    term = upper = Fraction(1)
    for n in range(1, terms + 1):
        term = term * y / n
        upper += term
    lower = upper + term * y / (terms + 1)
    scale = 1 << bits
    a = (lower * scale) // 1
    b = -((-upper * scale) // 1)
    for _ in range(9):
        a = a * a // scale
        b = (b * b + scale - 1) // scale
    return Fraction(a, scale), Fraction(b, scale)


def exp_negative(x):
    """Round an exponential to the binary32 grid only on endpoint agreement."""
    for terms, bits in [(24, 128), (48, 256), (96, 512)]:
        a, b = exp_bounds(Fraction(x, ONE), terms, bits)
        lo, hi = [rn(v.numerator * ONE, v.denominator) for v in (a, b)]
        if lo == hi:
            return lo
    raise ArithmeticError("exp rounding undecided")


def total(xs):
    out = 0
    for x in xs:
        out = rn(out + x)
    return out


def dot(xs, ys):
    return total(rn(x * y, ONE) for x, y in zip(xs, ys, strict=True))


def linear(xs, matrix):
    return [dot(xs, col) for col in zip(*matrix, strict=True)]


def add(xs, ys):
    return [rn(x + y) for x, y in zip(xs, ys, strict=True)]


def forward(w, tokens):
    r = [add(w["E"][t], p) for t, p in zip(tokens, w["P"], strict=True)]
    q = linear(r[-1], w["Q"])
    scale = sqrt_int(len(q))
    s = [rn(dot(q, linear(row, w["K"])) * ONE, scale) for row in r]
    h = [exp_negative(rn(x - max(s))) for x in s]
    den = total(h)
    weights = [rn(x * ONE, den) for x in h]
    values = [linear(row, w["V"]) for row in r]
    z = linear(weights, values)
    return linear(add(r[-1], linear(z, w["O"])), w["U"])


def real_margin(w, tokens):
    """Separate real graph. Enclose all normalized margins, in units of 1e-12."""
    def exact(x, matrix):
        return [sum(a * b for a, b in zip(x, col, strict=True))
                for col in zip(*matrix, strict=True)]

    # Integer degrees in ONE: r=1, q/key/value=2, score numerator=4.
    r = [[a + b for a, b in zip(w["E"][t], p, strict=True)]
         for t, p in zip(tokens, w["P"], strict=True)]
    q = exact(r[-1], w["Q"])
    s = [sum(a * b for a, b in zip(q, exact(row, w["K"]), strict=True)) for row in r]
    scale = 1 << 192
    root = isqrt(len(q) * scale**2)
    weights = []
    for score in s:
        diff = (score - max(s)) * scale
        lo = exp_bounds(Fraction(diff, root * ONE**4))[0]
        hi = exp_bounds(Fraction(diff, (root + 1) * ONE**4))[1]
        weights.append((lo, hi))
    # Real distributivity only. r_last U has degree 2, r_i V O U has degree 4.
    direct = exact(r[-1], w["U"])
    paths = [exact(exact(exact(row, w["V"]), w["O"]), w["U"]) for row in r]
    den = [sum(bound) * ONE**4 for bound in zip(*weights, strict=True)]
    margins = []
    m = max(tokens)
    for j in range(len(direct)):
        if j == m:
            continue
        low = high = Fraction(0)
        for h, path in zip(weights, paths, strict=True):
            c = path[m] - path[j] + (direct[m] - direct[j]) * ONE**2
            low += min(h[0] * c, h[1] * c)
            high += max(h[0] * c, h[1] * c)
        margins.append((min(low / d for d in den), max(high / d for d in den)))
    a, b = (min(side) * 10**12 for side in zip(*margins, strict=True))
    return [a // 1, -((-b) // 1)]


def load_npz(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return np.load(path, allow_pickle=False)


def read_base(seed):
    return json.loads((OLD / f"results/base/4-64-{seed}.json").read_text("utf-8"))


def old_mask(seed, base):
    with load_npz(OLD / f"results/base/4-64-{seed}.npz", base["cert_sha256"]) as f:
        return np.unpackbits(f["mask"], axis=-1, count=64).astype(bool)


def read_weights(seed, base):
    sha = base["model"]["sha256"]
    with load_npz(OLD / f"models/4-64-{seed}.npz", sha) as f:
        if any(a.dtype.str != "<f4" or not np.isfinite(a).all() for a in f.values()):
            raise ValueError("Expected finite binary32 arrays")
        return {k: [[int(float(x) * ONE) for x in row] for row in f[k]] for k in "EPQKVOU"}


def branch_counts(seed):
    """Count possible score maxima conservatively. No winner checks here."""
    base = read_base(seed)
    mask = old_mask(seed, base)
    w = read_weights(seed, base)
    rows = [[add(e, p) for e in w["E"]] for p in w["P"]]
    keys = [[linear(r, w["K"]) for r in rs] for rs in rows]
    scale = sqrt_int(32)
    hist = {}
    for q, row in enumerate(rows[-1]):
        query = linear(row, w["Q"])
        scores = [[rn(dot(query, k) * ONE, scale) for k in ks] for ks in keys]
        last = scores[-1][q]
        for m, n in np.argwhere(mask[q].any(axis=-1)).tolist():
            allowed = np.flatnonzero(mask[q, m, n]).tolist() if n else []
            # At length four there are at most three choices of low slots.
            candidates = {last}
            floors = []
            for slots in combinations(range(3), n):
                floor = last
                for i in range(3):
                    options = [scores[i][t] for t in allowed] if i in slots else [scores[i][m]]
                    floor = max(floor, min(options))
                    candidates.update(options)
                floors.append(floor)
            minimum = min(floors)
            size = sum(s >= minimum for s in candidates)
            hist[size] = hist.get(size, 0) + 1
    return dict(seed=seed, groups=sum(hist.values()), branches_upper=sum(n*c for n,c in hist.items()),
                groups_by_candidate_count={str(n): hist[n] for n in sorted(hist)})


def probe(seed, tokens):
    base = read_base(seed)
    w = read_weights(seed, base)
    y = forward(w, tokens)
    m, q = max(tokens), tokens[-1]
    low = [t for t in tokens[:-1] if t < m]
    mask = old_mask(seed, base)
    member = all(mask[q, m, len(low), t] for t in (low or [m]))
    j = max((c for c in range(len(y)) if c != m), key=y.__getitem__)
    margin = Fraction(y[m] - y[j], ONE)
    return dict(seed=seed, sha256=base["model"]["sha256"], tokens=tokens, old_cubic_member=member,
                target=m, predicted=y.index(max(y)), competitor=j,
                margin_exact=str(margin), margin_decimal=float(margin),
                real_margin_interval_in_1e_minus_12=real_margin(w, tokens))


def inventory():
    """Recount old candidate sets. Do not reinterpret them as real/FP32 proofs."""
    seeds = sorted(map(int, json.loads((OLD / "models/4-64.json").read_text("utf-8"))["models"]))
    groups = inputs = audit = disagreements = 0
    for seed in seeds:
        base = read_base(seed)
        mask = old_mask(seed, base)
        counts = mask.sum(axis=-1)
        if not np.array_equal(counts[:, :, 0], np.diagonal(mask[:, :, 0], axis1=1, axis2=2)):
            raise ValueError("Bad sentinel")
        count = int(counts[:, :, 0].sum())
        for n in (1, 2, 3):
            count += comb(3, n) * int((counts[:, :, n] ** n).sum())
        if count != base["check"]["accepted"]:
            raise ValueError(f"Historical count mismatch: {seed}")
        inputs += count
        groups += int(np.count_nonzero(counts))
        audit += base["baseline"]["audit"]["count"]
        disagreements += base["baseline"]["audit"]["fp32_disagreements"]
    return dict(models=len(seeds), candidate_groups=groups, candidate_inputs=inputs,
                domain=len(seeds) * 64**4, historical_targeted_checks=audit,
                historical_fp32_disagreements=disagreements)


def main():
    data = json.loads((OLD / "results/boundary.json").read_text("utf-8"))
    cases = [(s, read_base(s)["baseline"]["audit"]["closest"]["tokens"])
             for s in (17194, 1951)] + [(a["seed"], a["x"]) for a in data]
    result = dict(historical=inventory(), reference_probes=[probe(s, x) for s, x in cases],
                  maximum_score_branches=[branch_counts(s) for s in (123, 17194, 1951)])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
