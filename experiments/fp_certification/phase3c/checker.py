"""Independent recomputation of Phase 3B (9), (11), (13) and (15).

The proof path depends on Python integer arithmetic and .arithmetic only.
NumPy is used solely to unpack externally pinned Gross archives.
"""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path

from .arithmetic import ONE, MAX, front, exp_neg, rn, Unresolved

OLD = Path(__file__).resolve().parents[2] / "gross_reproduction"
MODEL_MANIFEST = "dfdf2bbcc0f1c58d2593fb9907f8aac601115c4039c6ac53b539fd710cac02d5"
FORMAT = "phase3c-v1"
GRAPH = "F-binary32-rne-gradual-sum-left-mul-add-separate-crsqrt-crexp-last-max-strict"
RULE = "tight-global-Vmax-delta-box-xi0-dp-replay-floor40"
LB_BITS = 40
MAX_BYTES = 96 * 1024**2


class Invalid(ValueError):
    """A malformed input or a false certificate."""


def require(test, reason):
    if not test:
        raise Invalid(reason)


def decode(bits):
    """Map a finite binary32 payload to integral units, preserving subnormals."""
    exponent, frac = (bits >> 23) & 255, bits & 0x7fffff
    require(exponent != 255, "nonfinite weight")
    value = ((1 << 23) | frac) << (exponent - 1) if exponent else frac
    return -value if bits >> 31 else value


def load_official(seed):
    import numpy as np
    require(type(seed) is int, "invalid seed")
    path = OLD / "models"
    manifest = (path / "4-64.json").read_bytes()
    require(sha256(manifest).hexdigest() == MODEL_MANIFEST, "untrusted archive manifest")
    info = json.loads(manifest)["models"].get(str(seed))
    require(info and info["seed"] == seed, "unknown official seed")
    data = (path / f"4-64-{seed}.npz").read_bytes()
    require(sha256(data).hexdigest() == info["sha256"], "model archive digest")
    w = {}
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted("EPQKVOU"), "weight names")
        for name in "EPQKVOU":
            arr = archive[name]
            require(arr.dtype.str == "<f4" and arr.ndim == 2, "expected binary32 matrix")
            w[name] = [[decode(x) for x in row] for row in arr.view("<u4").tolist()]
    require(validate(w) == (4, 64, 32), "wrong official dimensions")
    return w


def validate(w):
    require(type(w) is dict and set(w) == set("EPQKVOU"), "expected seven weights")
    require(all(type(mat) is list and mat and all(type(r) is list for r in mat) for mat in w.values()),
            "expected nonempty list matrices")
    k, v, d = len(w["P"]), len(w["E"]), len(w["E"][0])
    require(2 <= k <= 32 and 2 <= v <= 256 and 1 <= d <= 256, "unsupported dimensions")
    for name, mat in w.items():
        rows = {"E": v, "P": k}.get(name, d)
        columns = v if name == "U" else d
        require(len(mat) == rows and all(len(r) == columns for r in mat), "weight shape")
        for row in mat:
            for x in row:
                require(type(x) is int and abs(x) <= MAX and rn(x) == x, "weight off binary32 grid")
    return k, v, d


def group_size(k, v, q, m, n, S):
    require(all(type(a) is int for a in (q, m, n)) and 0 <= q <= m < v
            and 0 <= n <= k-1-(q < m), "invalid q,m,n")
    require(type(S) is list and len(S) <= m and all(type(t) is int and 0 <= t < m for t in S)
            and S == sorted(set(S)) and bool(S) == bool(n), "invalid low-token set or sentinel")
    return comb(k-1, n) * len(S)**n


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def add(a, b):
    return [x+y for x, y in zip(a, b, strict=True)]


def minima(a, b):
    return [min(x, y) for x, y in zip(a, b, strict=True)]


class Kernel:
    """All scores, constants, edge costs and DP minima are exact until final floor."""

    def __init__(self, w):
        k, v, d = self.k, self.v, self.d = validate(w)
        self.r, self.scores, values = front(w)
        self.columns = list(zip(*w["U"], strict=True))
        out = list(zip(*w["O"], strict=True))
        out_abs = [list(map(abs, col)) for col in out]
        # Inputs are grid integers. Both VO and Z have units ONE^-2.
        self.vo = [[[dot(x, col) for col in out] for x in layer] for layer in values]
        self.z = [[[dot(list(map(abs, x)), col) for col in out_abs] for x in layer] for layer in values]

        # Pull the q-dependent term u|r| out of B_y. H uses all V choices at
        # each slot, including the final slot. H is independent of M and q.
        u, eta = Fraction(1, 2**24), Fraction(1, 2**150)
        A = 1 + u
        gd = A**d - 1
        tk, td = k*A**(k-1)*eta, d*A**(d-1)*eta
        H = [sum(max(abs(x[a]) for x in layer) for layer in values) for a in range(d)]
        bz = [A**k * eta * h / ONE + tk for h in H]
        by0 = [A * (A**d * dot(bz, col) / ONE + td) for col in out_abs]
        kap = A**(2+k+d) - 1
        # Integer coefficients for alpha and beta in one common dyadic scale.
        coefs = [Fraction(1, ONE**2), u/ONE**2, gd*A/ONE**2, 2*td,
                 Fraction(1, ONE**3), kap/ONE**3, gd*(1+kap)/ONE**3]
        coefs += [b/ONE for b in by0] + [gd*b/ONE for b in by0]
        scale = max(c.denominator for c in coefs)
        require(scale & (scale-1) == 0 and all(scale % c.denominator == 0 for c in coefs),
                "non-dyadic coefficient")
        self.coeff = [c.numerator * (scale // c.denominator) for c in coefs]
        # Endpoints have common denominator 2^(24*(k-1)), h has denominator ONE.
        self.shift = 24*(k-1)
        self.drop = scale.bit_length()-1 + self.shift + 149 - LB_BITS
        self.ends = []
        for i in range(1, k+1):
            p = k-max(2, i)+1
            self.ends.append(tuple(((2**24+sign)**p) << (self.shift-24*p) for sign in (-1, 1)))
        # Caches belong to one immutable model, and can be dropped with it.
        self.direction = lru_cache(maxsize=16)(self._direction)
        self.alpha = lru_cache(maxsize=512)(self._alpha)
        self.beta = lru_cache(maxsize=4096)(self._beta)

    def _direction(self, m):
        target = self.columns[m]
        result = []
        for j, rival in enumerate(self.columns):
            if j != m:
                delta = [x-y for x, y in zip(target, rival, strict=True)]
                both = [abs(x)+abs(y) for x, y in zip(target, rival, strict=True)]
                result.append((delta, list(map(abs, delta)), both))
        return result

    def _alpha(self, q, m):
        # a-C = r*delta - (By0+u|r|)*|delta| - gd*(By0+A|r|)*L - 2*tau_d.
        c = self.coeff
        residual = self.r[q]
        ar = list(map(abs, residual))
        offset = c[7:7+self.d]
        gd_offset = c[7+self.d:]
        vec = []
        for delta, absolute, both in self.direction(m):
            vec.append(c[0]*dot(residual, delta) - c[1]*dot(ar, absolute) - c[2]*dot(ar, both)
                       - c[3] - dot(offset, absolute) - dot(gd_offset, both))
        return [[a*(lo if a >= 0 else hi) for a in vec] for lo, hi in self.ends]

    def _beta(self, m, i, t):
        c = self.coeff
        y, z = self.vo[i][t], self.z[i][t]
        return [(c[4]*dot(y, delta) - c[5]*dot(z, absolute) - c[6]*dot(z, both)) << self.shift
                for delta, absolute, both in self.direction(m)]

    def _maxima(self, q, m, n, S):
        """Compute reachable maxima. Use min-max DP for a safe pruning threshold."""
        scores = self.scores[q]
        last = scores[-1][q]
        possible = {last}
        floors = {0: last}
        for row in scores[:-1]:
            picks = [(0, row[m])]
            if S:
                picks.append((1, min(row[t] for t in S)))
                possible.update(row[t] for t in S)
            possible.add(row[m])
            nxt = {}
            for c, old in floors.items():
                for low, s in picks:
                    if c+low <= n:
                        floor = max(old, s)
                        key = c+low
                        if key not in nxt or floor < nxt[key]:
                            nxt[key] = floor
            floors = nxt
        return sorted(s for s in possible if s >= floors[n])

    def evaluate(self, q, m, n, S):
        """Return M -> (multiplicity, signed integer floors in increasing rival order)."""
        size = group_size(self.k, self.v, q, m, n, S)
        scores = self.scores[q]
        alpha = self.alpha(q, m)
        output = {}
        width = self.v-1
        for M in self._maxima(q, m, n, S):
            states = {(0, False): (1, [0]*width)}
            for i, row in enumerate(scores):
                last = i == self.k-1
                options = [q] if last else S + [m]
                # Aggregate parallel edges. Keep multiplicity and per-rival minima separately.
                edges = {}
                for t in options:
                    if row[t] > M:
                        continue
                    key = (int(not last and t < m), row[t] == M)
                    h = exp_neg(rn(row[t]-M))
                    beta = self.beta(m, i, t)
                    values = [h*(a+b) for a, b in zip(alpha[i], beta, strict=True)]
                    if key in edges:
                        multiplicity, previous = edges[key]
                        edges[key] = (multiplicity+1, minima(previous, values))
                    else:
                        edges[key] = (1, values)
                nxt = {}
                for (c, seen), (count, costs) in states.items():
                    for (low, hit), (mult, edge) in edges.items():
                        if c+low > n:
                            continue
                        key = (c+low, seen or hit)
                        ways = count*mult
                        new = add(costs, edge)
                        if key in nxt:
                            old_count, old_costs = nxt[key]
                            ways += old_count
                            new = minima(old_costs, new)
                        nxt[key] = (ways, new)
                states = nxt
                if not states:
                    break
            if (n, True) in states:
                count, best = states[n, True]
                output[M] = count, tuple(cost >> self.drop for cost in best)
        require(sum(c for c, _ in output.values()) == size, "branch partition failure")
        return output
