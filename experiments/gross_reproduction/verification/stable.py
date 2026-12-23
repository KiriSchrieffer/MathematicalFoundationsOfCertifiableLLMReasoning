"""Independent, cancellation-resistant Cubic audit on an already submitted mask.

For fixed q,m and each rival, multiply the desired logit inequality by the
positive softmax denominator. With at least one lower prefix token, upper
bound the direct path and each token's output contrast separately. For a
chosen slot the best signed contribution then depends only on whether it is
assigned m or an allowed lower token. Assign the n largest or n smallest
position weights to lower tokens, checking both endpoints. Sum the weights
of the complementary slots explicitly. No difference of two large masses
is used to recover the mass of a small, but possibly decisive, set of slots.

This is an FP64 audit with a fixed margin guard, not an interval proof.
"""
import math

import numpy as np


GUARD = 1.e-10


def check(w, mask):
    """Return the certified sequence count or raise on any invalid group."""
    e, p, q, k, v, o, u = (np.asarray(w[t], np.float64) for t in "EPQKVOU")
    size, width = e.shape
    length = len(p)
    if (size < 2 or length < 2 or mask.dtype != np.bool_
            or mask.shape != (size, size, length, size)
            or p.shape != (length, width) or u.shape != (width, size)
            or any(t.shape != (width, width) for t in (q, k, v, o))):
        raise ValueError("invalid architecture or Cubic mask")
    last = e + p[-1]
    query = last @ q

    def attention_factors(rows):
        scores = (query @ (rows @ k).T) / math.sqrt(width)
        return np.exp(scores - scores.max(axis=1, keepdims=True))

    token = attention_factors(e)
    position = attention_factors(p)
    # Reject degenerate exponent ranges even if the dangerous token would be
    # outside a particular group. Representability is checked before summing.
    if not token.min() * position.min() * GUARD > np.finfo(np.float64).tiny:
        raise ArithmeticError("unsafe scale in attention product")
    ordered = np.sort(position[:, :-1], axis=1)
    asc = np.cumsum(ordered, axis=1)
    desc = np.cumsum(ordered[:, ::-1], axis=1)
    # Each column selects n=1,...,K-1 slots. Column K-1 has no complement.
    low_rest = np.column_stack((asc[:, -2::-1], np.zeros(size)))
    high_rest = np.column_stack((desc[:, -2::-1], np.zeros(size)))
    final = position[:, -1] * token.diagonal()
    direct = last @ u
    value = (e @ v) @ (o @ u)
    positional = (p @ v) @ (o @ u)
    if not all(np.isfinite(x).all() for x in (direct, value, positional)):
        raise ArithmeticError("nonfinite path")
    coeffs = [math.comb(length-1, n) for n in range(1, length)]
    result = 0
    for m in range(size):
        offered = mask[:, m]
        if (offered[m+1:].any() or offered[:m, -1].any() or offered[:, 0, :m].any()
                or offered[:, 0, m+1:].any() or offered[:, 1:, m:].any()):
            raise ValueError(f"infeasible group at m={m}")
        end = m+1
        rivals = np.arange(size) != m

        def contrast(matrix):
            return matrix[:, rivals] - matrix[:, m:m+1]

        skip = contrast(direct[:end])
        paths = contrast(value[:end]) + contrast(positional).max(0)
        selected = offered[:end, 0, m]
        # All prefix slots are m. Keep a common competitor for the two paths.
        z = (asc[:end, -1] * token[:end, m])[:, None] * (skip + paths[m] + GUARD)
        z += final[:end, None] * (skip + paths + GUARD)
        if not (z[selected] < 0).all():
            raise ArithmeticError(f"failed zero-count group at m={m}")
        result += int(selected.sum())
        if m == 0:
            continue

        groups = offered[:end, 1:, :m]
        sizes = groups.sum(2)
        present = sizes > 0
        upper = skip.max(1)[:, None] + paths.max(1)[None, :] + GUARD
        weighted = token[:end, :end] * upper
        smaller = np.where(groups, weighted[:, None, :m], -np.inf).max(2)
        maximum = weighted[:, m:m+1]
        fixed = final[:end, None] * upper.diagonal()[:, None]
        for lows, highs in ((asc, high_rest), (desc, low_rest)):
            signed = smaller*lows[:end] + maximum*highs[:end] + fixed
            if not (signed[present] < 0).all():
                i, j = np.argwhere(present & ~(signed < 0))[0]
                raise ArithmeticError(f"failed Cubic group q={i}, m={m}, n={j+1}")
        # Convert before exponentiation. Counts may require 121 bits.
        for n, mult in enumerate(coeffs, 1):
            result += mult * sum(x**n for x in sizes[:, n-1].tolist())
    if not 0 <= result <= size**length:
        raise ArithmeticError("invalid total")
    return result
