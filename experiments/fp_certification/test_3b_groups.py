"""Finite checks of PROOFS.md on tiny models. No general certificate parser."""
import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb

if __package__:
    from . import preflight as p
else:
    import preflight as p


u, eta = F(1, 2**24), F(1, 2**150)
A = 1 + u


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def plus(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def linear(x, w):
    return [dot(x, col) for col in zip(*w, strict=True)]


def scaled(a, x):
    return [a * y for y in x]


def decode(x):
    return [F(y, p.ONE) for y in x]


def model(kind):
    """Small exact dyadics. First model has a tie between positional scores."""
    if kind == "signed":
        w = dict(E=[[1, -1], [2, 1], [-1, 2]], P=[[0, 0], [1, 0], [0, 0]],
                 Q=[[1, 2], [1, -1]], K=[[1, 1], [-2, 1]], V=[[2, 1], [0, -1]],
                 O=[[1, 1], [-1, 2]], U=[[-1, 2, 0], [1, -1, 1]])
    else:
        scale = 5 if kind == "max" else 160
        w = dict(E=[[1, t] for t in range(4)], P=[[0, F(1, 16)], [0, 0], [0, 0], [0, F(-1, 16)]],
                 Q=[[1, 0], [0, 0]], K=[[0, 0], [scale, 0]], V=[[1, 0], [0, 1]],
                 O=[[0, 0], [0, 16]], U=[[-16*t*t for t in range(4)], [2*t for t in range(4)]])
    return {k: [[int(x * p.ONE) for x in row] for row in mat] for k, mat in w.items()}


def front(w, q):
    # Exact integer-unit binary32 operators used only in the operations of (F).
    rows = [[p.add(e, pos) for e in w["E"]] for pos in w["P"]]
    query = p.linear(rows[-1][q], w["Q"])
    scale = p.sqrt_int(len(query))
    scores = [[p.rn(p.dot(query, p.linear(x, w["K"])) * p.ONE, scale)
               for x in row] for row in rows]
    values = [[decode(p.linear(x, w["V"])) for x in row] for row in rows]
    return decode(rows[-1][q]), scores, values


def cost_tables(w, branch, j, tight):
    """Closed coefficients in (9), and a separate pointwise evaluation of (5)-(8)."""
    r, m, rows = branch
    k, d = len(rows), len(r)
    o = list(map(decode, w["O"]))
    abs_o = [list(map(abs, row)) for row in o]
    target, other = [decode([row[c] for row in w["U"]]) for c in (m, j)]
    delta = plus(target, scaled(-1, other))
    abs_delta = list(map(abs, delta))
    both = plus(list(map(abs, target)), list(map(abs, other)))
    H = [sum(max(abs(v[a]) for _, _, _, v in row) for row in rows) for a in range(d)]
    gk, gd = [A**(l if tight else 2*l) - 1 for l in (k, d)]
    tk, td = [eta*l*A**(l-1) if tight else eta*2*l*A**(2*l) for l in (k, d)]
    omega = 0 if tight else eta
    Bz = [(1+gk)*eta*x + tk for x in H]
    Bo = [(1+gd)*x + td for x in linear(Bz, abs_o)]
    By = [A*x + u*abs(y) + omega for x, y in zip(Bo, r, strict=True)]
    kappa = A**2 * (1+gk) * (1+gd) - 1
    C = dot(By, abs_delta) + gd*dot(plus(list(map(abs, r)), By), both) + 2*td
    a = dot(r, delta)

    def coefficients(v):
        Z = linear(list(map(abs, v)), abs_o)
        loss = kappa*dot(Z, abs_delta) + gd*(1+kappa)*dot(Z, both)
        return dot(linear(v, o), delta) - loss

    def pointwise(tokens, lam):
        z = [sum(t*x for t, x in zip(lam, col, strict=True)) for col in zip(*tokens, strict=True)]
        sz = [sum(t*abs(x) for t, x in zip(lam, col, strict=True)) for col in zip(*tokens, strict=True)]
        rz = [(u + A*gk)*s + (1+gk)*eta*h + tk for s, h in zip(sz, H, strict=True)]
        so = linear(sz, abs_o)
        ro = plus(linear(rz, abs_o), [gd*x + td for x in linear(plus(sz, rz), abs_o)])
        sy = plus(list(map(abs, r)), so)
        ry = plus(ro, [u*x + omega for x in plus(sy, ro)])
        error = dot(ry, abs_delta) + gd*dot(plus(sy, ry), both) + 2*td
        center = dot(plus(r, linear(z, o)), delta)
        return center, error

    return a - C, [[coefficients(v) for _, _, _, v in row] for row in rows], pointwise


def optimize(rows, beta, n, alpha):
    """Aggregate by (low, hit), carrying (count, min, d_min, d_max).
    Separately retain every reachable rounded denominator with its cheapest cost.
    """
    k = len(rows)
    base = 1-u if alpha >= 0 else A
    theta = (F(0), F(1, 2), F(1))
    states = {(0, False): (1, [F(0)]*3, 0, 0)}
    exact = {(0, False, 0): F(0)}
    for i, (row, costs) in enumerate(zip(rows, beta, strict=True), 1):
        slots = defaultdict(list)
        for (low, hit, h, _), b in zip(row, costs, strict=True):
            slots[low, hit].append((h, F(h, p.ONE)*b))
        current, rounded = {}, {}
        factor = alpha*base**(k-max(2, i)+1)
        for (low, hit), choices in slots.items():
            edge = [min(val + t*factor*F(h, p.ONE) for h, val in choices) for t in theta]
            hmin, hmax = min(choices)[0], max(choices)[0]
            for (c, seen), (number, old, lo, hi) in states.items():
                if c + low > n:
                    continue
                key = c + low, seen or hit
                count, best, dl, dh = current.get(key, (0, [float("inf")]*3, p.MAX, 0))
                current[key] = (count + number*len(choices),
                                [min(a, v) for a, v in zip(best, plus(old, edge), strict=True)],
                                min(dl, p.rn(lo + hmin)), max(dh, p.rn(hi + hmax)))
            for (c, seen, den), value in exact.items():
                if c + low <= n:
                    for h, val in choices:
                        key = c + low, seen or hit, p.rn(den + h)
                        rounded[key] = min(rounded.get(key, float("inf")), value + val)
        states, exact = current, rounded
    if (n, True) not in states:
        return None
    count, minima, lo, hi = states[n, True]
    ext = alpha*F(lo if alpha >= 0 else hi, p.ONE)
    interp = [x + (1-t)*ext for t, x in zip(theta, minima, strict=True)]
    exact_min = min(value + alpha*F(den, p.ONE) for (c, b, den), value in exact.items() if c == n and b)
    return count, interp, exact_min, lo, hi


def run_checks(case, tight=True):
    stats = Counter()
    for name in ("max", "underflow", "signed"):
        w = model(name)
        k, v = len(w["P"]), len(w["E"])
        groups = defaultdict(list)
        for x in product(range(v), repeat=k):
            m = max(x)
            groups[x[-1], m, sum(t < m for t in x[:-1])].append((x, p.forward(w, x)))
        for (q, m, n), inputs in groups.items():
            case.assertEqual(len(inputs), comb(k-1, n)*m**n)
            stats["inputs"] += len(inputs)
            stats["groups"] += 1
            r, s, values = front(w, q)
            choices = [range(m+1)]*(k-1) + [[q]]
            branches = defaultdict(list)
            for x, y in inputs:
                M = max(s[i][t] for i, t in enumerate(x))
                branches[M].append((x, y))
            accepted = True
            count_sum = 0
            for M in {s[i][t] for i in range(k) for t in choices[i]}:
                rows = [[(int(i < k-1 and t < m), s[i][t] == M,
                          p.exp_negative(p.rn(s[i][t] - M)), values[i][t])
                         for t in choices[i] if s[i][t] <= M] for i in range(k)]
                if not branches[M]:
                    result = optimize(rows, [[0]*len(row) for row in rows], n, F(1))
                    case.assertIsNone(result)
                    stats["empty_branches"] += 1
                    continue
                stats["branches"] += 1
                for j in range(v):
                    if j == m:
                        continue
                    alpha, beta, pointwise = cost_tables(w, (r, m, rows), j, tight=tight)
                    count, bounds, exact, lo, hi = optimize(rows, beta, n, alpha)
                    case.assertEqual(count, len(branches[M]))
                    stats["branch_rival_pairs"] += 1
                    stats["negative_alpha" if alpha < 0 else "nonnegative_alpha"] += 1
                    denoms, weighted, relaxed = [], [], []
                    by_token = [dict(zip((t for t in choices[i] if s[i][t] <= M), costs, strict=True))
                                for i, costs in enumerate(beta)]
                    for x, y in branches[M]:
                        h = [p.exp_negative(p.rn(s[i][t] - M)) for i, t in enumerate(x)]
                        den = p.total(h)
                        denoms.append(den)
                        center, err = pointwise([values[i][t] for i, t in enumerate(x)], [F(a, den) for a in h])
                        case.assertLessEqual(abs(F(y[m]-y[j], p.ONE) - center), err)
                        weighted.append((center-err)*F(den, p.ONE))
                        local = sum(h[i]*by_token[i][t] for i, t in enumerate(x))
                        case.assertEqual(weighted[-1], (den*alpha + local)/p.ONE)
                        # Evaluate a common chain endpoint by forward recurrence, with no depth powers.
                        D = F(h[0], p.ONE)
                        for a in h[1:]:
                            D = (D + F(a, p.ONE))*(1-u if alpha >= 0 else A)
                        relaxed.append(weighted[-1] + alpha*(D - F(den, p.ONE)))
                    case.assertEqual((lo, hi), (min(denoms), max(denoms)))
                    case.assertEqual(exact, min(weighted))
                    case.assertEqual(bounds[-1], min(relaxed))
                    case.assertLessEqual(max(bounds), exact)
                    accepted &= bounds[-1] > 0
                count_sum += count
            case.assertEqual(count_sum, len(inputs))
            if accepted:
                stats["accepted_groups"] += 1
                stats["accepted_inputs"] += len(inputs)
                for _, y in inputs:
                    case.assertTrue(all(y[m] > y[j] for j in range(v) if j != m))
    return dict(stats)


class GroupTests(unittest.TestCase):
    def test_small_models(self):
        for tight in (False, True):
            with self.subTest(tight=tight):
                stats = run_checks(self, tight)
                self.assertEqual(stats["inputs"], 2*4**4 + 3**3)
                for key in ("negative_alpha", "nonnegative_alpha", "empty_branches", "accepted_groups"):
                    self.assertGreater(stats[key], 0)
                self.assertLess(stats["accepted_inputs"], stats["inputs"])

    def test_exact_denominator_can_recover_a_strict_bound(self):
        # Scalar state test, h=(1,0), D=1. The box allows 1-u.
        rows = [[(1, True, p.ONE, [])], [(0, False, 0, [])]]
        _, bounds, exact, _, _ = optimize(rows, [[-1+u/2], [0]], 1, F(1))
        self.assertEqual(bounds, [u/2, 0, -u/2])
        self.assertEqual(exact, u/2)

    def test_noncontiguous_and_tied_maximum(self):
        # Only 0 and 2 allowed below m=3. Last q=3 always hits M.
        rows = [[(1, False, p.ONE//2, []), (1, True, p.ONE, []), (0, True, p.ONE, [])]
                for _ in range(3)] + [[(0, True, p.ONE, [])]]
        count, _, _, _, _ = optimize(rows, [[0]*len(row) for row in rows], 2, F(1))
        self.assertEqual(count, 3*2**2)


if __name__ == "__main__":
    for tight in (False, True):
        print("tight" if tight else "original", run_checks(unittest.TestCase(), tight))
