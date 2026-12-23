"""Exhaustive differential audit for the 240-model development grid.

The reference side uses the older scalar simulator, direct (5)-(8) recurrences
on basis vectors, and explicit enumeration. No checker tables or DP transitions
are used to establish the expected answers.
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .. import preflight as ref
from . import arithmetic


def synthetic(v, k, d, repetition):
    """Serialize raw matrices in EPQKVOU order, C order, little-endian f32."""
    generator = np.random.Generator(np.random.PCG64((v, k, d, repetition)))
    shapes = [(v, d), (k, d)] + [(d, d)]*4 + [(d, v)]
    matrices = [generator.integers(-16, 17, size=s) for s in shapes]
    raw = b"".join((m / 16).astype("<f4").tobytes() for m in matrices)
    w = {name: [[x*(ref.ONE//16) for x in row] for row in m.tolist()]
         for name, m in zip("EPQKVOU", matrices, strict=True)}
    return w, raw


def _decode(row):
    return [F(t, ref.ONE) for t in row]


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _linear(row, matrix):
    return [_dot(row, col) for col in zip(*matrix, strict=True)]


def reference_tables(w):
    """Derive edge costs by homogenizing the pointwise recurrences (5)-(8).

    D and the unnormalized weights h are formal variables. Evaluate on each
    basis vector to find D's coefficient and each h_i's coefficient. D=0
    here refers to the homogeneous polynomial, never to a division in (F).
    """
    k, v, d = len(w["P"]), len(w["E"]), len(w["Q"])
    rows = [[ref.add(e, pos) for e in w["E"]] for pos in w["P"]]
    keys = [[ref.linear(r, w["K"]) for r in layer] for layer in rows]
    values = [[_decode(ref.linear(r, w["V"])) for r in layer] for layer in rows]
    scale = ref.sqrt_int(d)
    scores = []
    for r in rows[-1]:
        query = ref.linear(r, w["Q"])
        scores.append([[ref.rn(ref.dot(query, key)*ref.ONE, scale) for key in layer] for layer in keys])
    H = [sum(max(abs(t[a]) for t in layer) for layer in values) for a in range(d)]
    O = list(map(_decode, w["O"]))
    abs_O = [list(map(abs, row)) for row in O]
    U = [_decode(col) for col in zip(*w["U"], strict=True)]
    u, eta = F(1, 2**24), F(1, 2**150)
    A = 1+u
    gk, gd = A**k-1, A**d-1
    tk, td = k*A**(k-1)*eta, d*A**(d-1)*eta

    def basis(D, r, val):
        sz = list(map(abs, val))
        rz = [(u + A*gk)*z + D*((1+gk)*eta*h + tk) for z, h in zip(sz, H, strict=True)]
        so = _linear(sz, abs_O)
        ro = [(1+gd)*err + gd*s + D*td for err, s in zip(_linear(rz, abs_O), so, strict=True)]
        sy = [D*abs(a) + b for a, b in zip(r, so, strict=True)]
        ry = [err + u*(s + err) for err, s in zip(ro, sy, strict=True)]
        y = [D*a + b for a, b in zip(r, _linear(val, O), strict=True)]
        return y, ry, [a+b for a, b in zip(sy, ry, strict=True)], D

    zero = [F(0)]*d
    direct = [basis(1, _decode(r), zero) for r in rows[-1]]
    paths = [[basis(0, zero, val) for val in layer] for layer in values]
    result = {}
    for m in range(v):
        for j in range(v):
            if m == j:
                continue
            delta = [a-b for a, b in zip(U[m], U[j], strict=True)]
            colabs = [abs(a) + abs(b) for a, b in zip(U[m], U[j], strict=True)]

            def lower(y, ry, mag, D):
                loss = _dot(ry, map(abs, delta)) + gd*_dot(mag, colabs) + D*2*td
                return _dot(y, delta) - loss

            # Common denominator for the homogeneous coefficients. For this
            # rational recurrence all denominators are powers of two.
            coeffs = [lower(*b) for b in direct] + [lower(*b) for layer in paths for b in layer]
            common = max(x.denominator for x in coeffs)
            integers = []
            for x in coeffs:
                multiple, remainder = divmod(common, x.denominator)
                if remainder:
                    raise ArithmeticError("non-dyadic coefficient")
                integers.append(x.numerator * multiple)
            result[m, j] = integers[:v], integers[v:], common
    return scores, result


def exhaustive(w, kernel):
    """Check every sequence, raw logit, reachable branch, rival and DP bound."""
    k, v = len(w["P"]), len(w["E"])
    scores, coeffs = reference_tables(w)
    stats = Counter()
    # Each branch tracks number of members, strict correctness and minima.
    expected = {}
    power = 24*(k-1)
    for x in product(range(v), repeat=k):
        q, m = x[-1], max(x)
        n = sum(t < m for t in x[:-1])
        y = ref.forward(w, x)
        if y != list(arithmetic.forward(w, x)):
            raise ArithmeticError(f"scalar implementations disagree at {x}")
        s = [scores[q][i][t] for i, t in enumerate(x)]
        M = max(s)
        h = [ref.exp_negative(ref.rn(a-M)) for a in s]
        D = ref.total(h)
        # Compute extremal shared chains directly, independent of suffix powers.
        lo = hi = h[0]
        for i, a in enumerate(h[1:]):
            lo = (lo + (a << (24*i))) * (2**24-1)
            hi = (hi + (a << (24*i))) * (2**24+1)
        if not lo <= (D << power) <= hi:
            raise ArithmeticError(f"denominator not enclosed at {x}")
        best = max(y)
        ties = y.count(best)
        strict = ties == 1 and y[m] == best
        stats["inputs"] += 1
        stats["logits_compared"] += v
        stats["correct"] += y.index(best) == m
        stats["strict_correct"] += strict
        stats["ties"] += ties > 1
        stats["target_ties"] += ties > 1 and y[m] == best
        minima = []
        for j in range(v):
            if j == m:
                continue
            direct, paths, common = coeffs[m, j]
            value = sum(a * paths[i*v+t] for i, (a, t) in enumerate(zip(h, x, strict=True)))
            # No rounding to certificate precision in the soundness comparison.
            actual_d_lower = direct[q]*D + value
            if actual_d_lower * ref.ONE > (y[m]-y[j])*D*common:
                raise ArithmeticError(f"pointwise bound unsound at {x}, rival {j}")
            relaxed = min(direct[q]*lo, direct[q]*hi) + (value << power)
            if relaxed > actual_d_lower << power:
                raise ArithmeticError(f"shared relaxation overestimates at {x}, rival {j}")
            minima.append((relaxed << 40) // ((ref.ONE*common) << power))
        stats["pointwise_bounds"] += len(minima)
        group = expected.setdefault((q, m, n), {})
        if M not in group:
            group[M] = [1, strict, minima]
        else:
            acc = group[M]
            acc[0] += 1
            acc[1] &= strict
            acc[2] = [min(a, b) for a, b in zip(acc[2], minima, strict=True)]

    for (q, m, n), group in expected.items():
        if sum(row[0] for row in group.values()) != comb(k-1, n)*m**n:
            raise ArithmeticError(f"invalid census at {(q,m,n)}")
        checked = kernel.evaluate(q, m, n, list(range(m)) if n else [])
        if set(checked) != set(group):
            raise ArithmeticError(f"incorrect branch set at {(q,m,n)}")
        stats["groups"] += 1
        whole_group = True
        for M, (size, strict_ok, minima) in group.items():
            count, floors = checked[M]
            if count != size or list(floors) != minima:
                raise ArithmeticError(f"DP mismatch {(q,m,n,M)}: {(size,minima)} != {(count,floors)}")
            stats["branches"] += 1
            stats["dp_bounds"] += len(floors)
            if min(floors) > 0 and not strict_ok:
                raise ArithmeticError(f"false acceptance at {(q,m,n,M)}")
            whole_group &= min(floors) > 0
        if whole_group:
            stats["accepted_groups"] += 1
            stats["accepted_inputs"] += sum(row[0] for row in group.values())
    stats["false_acceptances"] = 0
    stats["forward_disagreements"] = 0
    stats["dp_disagreements"] = 0
    return dict(stats)


def run_case(config):
    from .checker import Kernel
    w, raw = synthetic(*config)
    # The original scalar implementation evaluates rational Taylor series.
    # Cache only this pure unary function within each isolated worker's case.
    with patch.object(ref, "exp_negative", lru_cache(maxsize=None)(ref.exp_negative)):
        try:
            stats = exhaustive(w, Kernel(w))
        except Exception as error:
            raise RuntimeError(f"failed small audit for {config}") from error
    return dict(config=config, sha256=sha256(raw).hexdigest(),
                f32le=base64.b64encode(raw).decode("ascii"), stats=stats, passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--suite", choices=["smoke", "full"], default="full")
    parser.add_argument("--output", type=Path, help="write a new JSON file instead of stdout")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        parser.error("choose 1 to 16 workers")
    if args.output and args.output.exists():
        parser.error("output already exists, choose a new path")
    configs = list(product((3, 5, 8), (2, 3, 4, 5), (1, 4), range(10)))
    if args.suite == "smoke":
        configs = [c for c in configs if c[3] == 0 and c[0]**c[1] <= 1024]
    # Submit long jobs first so workers finish together.
    configs.sort(key=lambda c: c[0]**c[1]*c[2], reverse=True)
    directory = Path(__file__).resolve().parent
    sources = ("small.py", "arithmetic.py", "checker.py", "../preflight.py")
    hashes = {name: sha256((directory/name).read_bytes()).hexdigest() for name in sources}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = sorted(pool.map(run_case, configs), key=lambda r: r["config"])
    elapsed = perf_counter() - start
    sums = Counter()
    for row in records:
        sums.update(row["stats"])
    if sums["inputs"] != sum(v**k for v, k, _, _ in configs):
        raise ArithmeticError("incomplete enumeration")
    if any(sha256((directory/name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
        raise RuntimeError("source changed during audit, rerun before publishing")
    report = dict(suite=args.suite, passed=True, workers=args.workers, elapsed_s=elapsed,
                  python=platform.python_version(), numpy=np.__version__, code_sha256=hashes,
                  configuration=["V", "K", "d", "repetition"],
                  generator="PCG64(config), int64[-16,16] / 16, EPQKVOU in C order",
                  raw_format="base64 binary32 little endian, SHA256 of decoded bytes",
                  comparison="F signed zeros identified, 2^-40 weighted DP floors, tight bounds",
                  models=len(records), totals=dict(sums), records=records)
    out = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(out)
        print(json.dumps({k:v for k,v in report.items() if k != "records"}, indent=2), file=sys.stderr)
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
