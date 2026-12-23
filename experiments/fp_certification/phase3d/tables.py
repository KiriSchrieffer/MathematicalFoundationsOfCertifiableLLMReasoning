"""Common data path. All numerical narrowing is directed integer arithmetic."""
from time import perf_counter
import numpy as np

from ..phase3c.checker import load_official, require
from ..phase3c.arithmetic import exp_neg, rn
from .coeff import coefficients
from .real import tables as real_tables

BITS = 44
Q = 1 << BITS
N = 193                     # three variable slots x 64 + fixed query
NAMES = ("rank", "bounds", "real", "a", "b", "C", "E", "acol", "bcol", "Ccol", "Ecol", "delta")


def prepare(seed):
    """Rank sorted by actual FP32 score. Reference normalization uses one positive
    dyadic real weight lower endpoint at that pivot, common to the whole branch.
    """
    t0 = perf_counter()
    w = load_official(seed)
    c = coefficients(w, BITS)
    s = c.pop("scores")
    t1 = perf_counter()
    nums, _, logits, log_shift = real_tables(w)
    real = np.asarray(logits, dtype=object)
    ticks = real >> (log_shift - BITS) if log_shift >= BITS else real << (BITS-log_shift)
    c["real"] = np.ascontiguousarray(ticks, dtype=np.int64)
    del ticks, logits, real
    t2 = perf_counter()
    # Delta intervals for each depth and lambda-sum upper bound 1/(1-u)^3.
    def ratio(lo,hi):
        return (lo*Q//hi, -((-lo*Q)//hi))
    c["delta"] = np.array([(ratio((2**24-1)**p,2**(24*p))[0],
                             ratio((2**24+1)**p,2**(24*p))[1]) for p in (3,3,2,1)]
                            + [(0,ratio(2**72,(2**24-1)**3)[1])], dtype=np.int64)
    # One joint table for all methods. Only ranks >= the last token score
    # and sources <= the branch maximum can actually be visited.
    rank = np.empty((64, N), dtype=np.int64)
    bounds = np.zeros((64, N, N, 4), dtype=np.int64)
    exp_neg.cache_clear()
    for q in range(64):
        scores = [x for layer in s[q][:3] for x in layer] + [s[q][-1][q]]
        weights = [x for layer in nums[q][:3] for x in layer] + [nums[q][-1][q]]
        unique = sorted(set(scores))
        ranks = {x:p for p,x in enumerate(unique)}
        rank[q] = [ranks[x] for x in scores]
        for p in range(ranks[scores[-1]], len(unique)):
            M = unique[p]
            denom = weights[scores.index(M)][0]
            require(denom > 0, "unresolved real pivot")
            row = []
            for score,(lo,hi) in zip(scores, weights, strict=True):
                if score > M:
                    row.append((0,0,0,0))
                    continue
                h = exp_neg(rn(score-M))
                row.append((h >> (149-BITS), -((-h) >> (149-BITS)),
                            (lo << BITS)//denom, -((-hi << BITS)//denom)))
            bounds[q,p] = row
    c["rank"], c["bounds"] = rank, bounds
    # Bound intermediate magnitudes before using native fixed-point operations.
    # All coefficients/real paths in [-128,128]. All attention weights in [0,2].
    require(0 <= bounds.min() and bounds.max() <= 2*Q, "weight scale out of range")
    for name in ("real","a","b","C","E","acol","bcol","Ccol","Ecol"):
        a = c[name]
        require(-128*Q <= a.min() <= a.max() <= 128*Q, "unsupported coefficient range")
    for name in ("C","E","Ccol","Ecol"):
        require(0 <= c[name].min() and c[name].max() <= Q, "unsupported loss range")
    for i in NAMES:
        require(c[i].flags.c_contiguous and c[i].dtype == np.int64, i)
    return [c[i] for i in NAMES], dict(coeff=t1-t0, real=t2-t1, exponent=perf_counter()-t2,
                                       total=perf_counter()-t0)
