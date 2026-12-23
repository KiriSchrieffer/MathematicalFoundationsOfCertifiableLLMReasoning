"""Strict real-graph tables for last-query single-head attention.

All returned quantities are Python integers. No rounded floating operation is
used in forming the real scores, logits, or exponential bounds. See the real
comparison lemma in ../PROOFS.md. The common score shift is fixed per query.
"""
from math import isqrt

from experiments.fp_certification.phase3c.checker import validate


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def _mv(x, columns):
    return [_dot(x, col) for col in columns]


def _exp_table(gaps, d, power, bits):
    """Bound exp(-gap / (2**power * sqrt(d))) by integer endpoints.

    For nonnegative z, floor(sqrt(floor(z))) = floor(sqrt(z)). Squaring
    the exact ratio lets us bracket the irrational division directly.
    """
    peak = max(map(lambda rows: max(map(max, rows)), gaps))
    spread = isqrt((peak*peak // d) >> (2*power)) + 1
    # Reserve dynamic range in addition to the requested significant bits:
    # e < 11/4 < 2**1.5. For extreme inputs permit zero lower endpoints;
    # this remains safe and bounds memory even for huge finite weights.
    shift = bits + min(1536, (3*spread+1)//2) + 2
    squares = min(spread, shift).bit_length() + 8
    guard = squares + 12
    work = shift + guard
    one = 1 << work
    divisor = d << (2*power)
    # After range reduction y <= 2**-8. Bound the last term by one
    # working unit. The enclosure holds for any positive truncation depth.
    depth, size = 1, 256
    while size < one:
        depth += 1
        size *= 256 * depth

    def bracket(gap):
        if not gap:
            return (1 << shift, 1 << shift)
        square = gap*gap << (2*work)
        x_lo = isqrt(square // divisor)
        if x_lo >= shift*one:
            return (0, 1)  # e > 2
        x_hi = x_lo + (x_lo*x_lo*divisor != square)
        # With y=x/2**squares, evaluating 1-y H/k from k=depth down
        # to 1 with H in [0,1] encloses adjacent alternating Taylor sums.
        # Both H and y are nonnegative. Reverse the endpoints at each step.
        lo, hi = 0, one
        cut = work + squares
        for k in range(depth, 0, -1):
            lo, hi = (one - 1 - (((x_hi*hi - 1) >> cut) // k),
                      one - ((x_lo*lo >> cut) // k))
        for _ in range(squares):
            lo, hi = lo*lo >> work, ((hi*hi-1) >> work) + 1
        return lo >> guard, ((hi-1) >> guard) + 1

    return ([[[bracket(g) for g in layer] for layer in query] for query in gaps], shift)


def tables(w, bits=128):
    """Return (nums, shift, logits, log_shift), indexed by [q][i][t].

    nums is a pair (lo,hi) in units 2**-shift enclosing exp(s_R-c_q),
    where c_q is the exact maximum over the complete position-token table.
    logits is a vector in units 2**-log_shift equal to (r_last+v_it W_O) U.
    These are unnormalized path contributions, not output probabilities.
    """
    if type(bits) is not int or not 32 <= bits <= 1024:
        raise ValueError("expected 32 to 1024 significant bits")
    _, _, d = validate(w)
    # Remove common zero bits, keeping integral units no larger than one.
    mask = 1 << 149
    for matrix in w.values():
        for row in matrix:
            for x in row:
                mask |= abs(x)
    trim = (mask & -mask).bit_length() - 1
    unit = 149 - trim
    w = {k: [[x >> trim for x in row] for row in mat] for k, mat in w.items()}
    Q, K, V, O, U = (list(zip(*w[name], strict=True)) for name in "QKVOU")
    rows = [[[a+b for a, b in zip(e, pos, strict=True)] for e in w["E"]] for pos in w["P"]]
    keys = [[_mv(row, K) for row in layer] for layer in rows]
    paths = [[_mv(_mv(_mv(row, V), O), U) for row in layer] for layer in rows]
    gaps, logits = [], []
    for r in rows[-1]:
        q = _mv(r, Q)
        scores = [[_dot(q, k) for k in layer] for layer in keys]
        peak = max(map(max, scores))
        gaps.append([[peak-s for s in layer] for layer in scores])
        # r*U has degree two in the weights, r_it*V*O*U has degree four.
        direct = [x << (2*unit) for x in _mv(r, U)]
        logits.append([[[a+b for a, b in zip(direct, path, strict=True)] for path in layer]
                       for layer in paths])
    nums, shift = _exp_table(gaps, d, 4*unit, bits)
    return nums, shift, logits, 4*unit
