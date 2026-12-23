"""Checked scalar semantics for the graph (F) in PROOFS.md.

All finite values are signed Python integers in units of 2**-149. Signed zeros
coincide. The model loader must validate the dimensions and grid of its seven
weight tables. No host floating point, vector library, or training code is used.
"""
from functools import lru_cache
from math import isqrt

ONE = 1 << 149
MAX = ((1 << 24) - 1) << 253


class Unresolved(ArithmeticError):
    """A finite precision budget could not determine a unique rounded value."""


def _dyadic(num, bits):
    """RN(num / 2**bits) in grid units, for addition and multiplication."""
    n = abs(num)
    if n > MAX << bits:
        raise OverflowError("exact operation outside finite binary32 range")
    shift = max(0, n.bit_length() - bits - 24)
    cut = bits + shift
    if not cut:
        return num
    coeff = n >> cut
    rest = n - (coeff << cut)
    half = 1 << (cut - 1)
    if rest > half or (rest == half and coeff & 1):
        coeff += 1
    return (-coeff if num < 0 else coeff) << shift


def rn(num, den=1):
    """Round exact grid units num/den to nearest binary32, ties to even."""
    if type(num) is not int or type(den) is not int or den <= 0:
        raise ArithmeticError("expected integer numerator and positive integer denominator")
    if den == 1:
        return _dyadic(num, 0)
    n = abs(num)
    if n > MAX * den:
        raise OverflowError("exact quotient outside finite binary32 range")
    whole = n // den
    shift = max(0, whole.bit_length() - 24)
    coeff = whole >> shift
    midpoint = ((2 * coeff + 1) << shift) * den
    if 2 * n > midpoint or (2 * n == midpoint and coeff & 1):
        coeff += 1
    return (-coeff if num < 0 else coeff) << shift


def up(num, den=1):
    """Round a nonnegative bound upward to the binary32 grid (Lemma 2)."""
    if type(num) is not int or type(den) is not int or num < 0 or den <= 0:
        raise ArithmeticError("invalid absolute range bound")
    if num > MAX * den:
        raise OverflowError("cannot certify finite binary32 range")
    whole = (num + den - 1) // den
    shift = max(0, whole.bit_length() - 24)
    return ((whole + (1 << shift) - 1) >> shift) << shift


def sqrt_int(d):
    """Return RN(sqrt(d)) for a positive unscaled integer dimension."""
    if type(d) is not int or d <= 0:
        raise ArithmeticError("invalid head dimension")
    square = d << 298
    if square > MAX * MAX:
        raise OverflowError("scale outside finite binary32 range")
    shift = 126 + (d.bit_length() - 1) // 2
    lower = isqrt(square >> (2 * shift))
    midpoint_squared = ((2 * lower + 1) << shift) ** 2
    if 4 * square > midpoint_squared or (4 * square == midpoint_squared and lower & 1):
        lower += 1
    return lower << shift


def _exp_bounds(mag, bits, depth):
    """Enclose exp(-mag/ONE) in integer multiples of 2**-bits.

    For y=mag/(512*ONE) in [0,1), adjacent alternating partial sums bracket
    exp(-y). Applying H -> 1-y*H/k for k=depth,...,1 to [0,1] evaluates
    the sums of degrees depth-1 and depth, rounding each step outward.
    The bracket stays nonnegative. Nine outward squares undo the scaling.
    """
    scale = 1 << bits
    lo, hi = 0, scale
    for k in range(depth, 0, -1):
        denom = k << 158
        lo, hi = (scale - (mag * hi + denom - 1) // denom,
                  scale - (mag * lo) // denom)
    for _ in range(9):
        lo, hi = (lo * lo) >> bits, (hi * hi + scale - 1) >> bits
    return lo, hi


@lru_cache(maxsize=262144, typed=True)
def exp_neg(x):
    """Return correctly rounded exp(x/ONE), or raise Unresolved."""
    if type(x) is not int or not -MAX <= x <= 0:
        raise ArithmeticError("expected a finite nonpositive shifted score")
    if x == 0:
        return ONE
    if x <= -150 * ONE:
        return 0  # exp(-150) < 2**-150, half the first subnormal
    for bits, depth in ((192, 20), (320, 42), (576, 80), (1024, 140)):
        lo, hi = _exp_bounds(-x, bits, depth)
        a, b = _dyadic(lo, bits - 149), _dyadic(hi, bits - 149)
        if a == b:
            return a
    raise Unresolved("exp bracket crosses a binary32 rounding boundary")


def dot(a, b):
    total = 0
    for left, right in zip(a, b, strict=True):
        product = _dyadic(left * right, 149)
        total = _dyadic(total + product, 0)
    return total


def linear(row, matrix):
    return [dot(row, column) for column in zip(*matrix, strict=True)]


def add(a, b):
    return [rn(x + y) for x, y in zip(a, b, strict=True)]


def _abs_linear(bounds, matrix):
    """Absolute upper bounds on each product and partial sum in graph order."""
    result = []
    for col in zip(*matrix, strict=True):
        acc = 0
        for limit, weight in zip(bounds, col, strict=True):
            acc = up(acc + up(limit * abs(weight), ONE))
        result.append(acc)
    return result


def _tail_range(w, residuals, values):
    # Every normalized rounded attention weight lies in [0,1] by Lemma 3.
    value_limits = [[max(map(abs, column)) for column in zip(*rows, strict=True)]
                    for rows in values]
    z = _abs_linear([ONE] * len(values), value_limits)
    output = _abs_linear(z, w["O"])
    residual = [max(map(abs, col)) for col in zip(*residuals, strict=True)]
    y = [up(a + b) for a, b in zip(output, residual, strict=True)]
    _abs_linear(y, w["U"])


def front(w):
    """Compute r[q], s[q][i][t], v[i][t] and prove global range safety.

    Considers every key token even in the last position. Overestimation may
    cause conservative refusal. A successful call covers every legal input.
    """
    rows = [[add(e, p) for e in w["E"]] for p in w["P"]]
    residuals = rows[-1]
    keys = [[linear(r, w["K"]) for r in layer] for layer in rows]
    values = [[linear(r, w["V"]) for r in layer] for layer in rows]
    scale = sqrt_int(len(residuals[0]))
    scores = []
    for r in residuals:
        query = linear(r, w["Q"])
        table = [[rn(dot(query, key) * ONE, scale) for key in layer] for layer in keys]
        if max(map(max, table)) - min(map(min, table)) > MAX:
            raise OverflowError("score shift may exceed finite binary32 range")
        scores.append(table)
    _tail_range(w, residuals, values)
    return residuals, scores, values


def forward(w, x):
    """Execute the specified scalar graph for one input, without range relaxation."""
    if len(x) != len(w["P"]) or any(type(t) is not int or not 0 <= t < len(w["E"]) for t in x):
        raise ValueError("invalid token sequence")
    rows = [add(w["E"][t], pos) for t, pos in zip(x, w["P"], strict=True)]
    query = linear(rows[-1], w["Q"])
    scale = sqrt_int(len(query))
    scores = [rn(dot(query, linear(r, w["K"])) * ONE, scale) for r in rows]
    maximum = max(scores)
    h = [exp_neg(rn(s - maximum)) for s in scores]
    den = 0
    for value in h:
        den = rn(den + value)
    if not ONE <= den <= min(len(x), 1 << 24) * ONE:
        raise ArithmeticError("softmax denominator violates Lemma 3")
    probs = [rn(value * ONE, den) for value in h]
    z = linear(probs, [linear(r, w["V"]) for r in rows])
    y = add(rows[-1], linear(z, w["O"]))
    return linear(y, w["U"])
