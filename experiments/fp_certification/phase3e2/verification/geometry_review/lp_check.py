"""Exact certificates for the shared two-resource and scalar LPs.

An explicit feasible dual bounds the original interval relaxation. Integer
values use direct subset enumeration. No assumption on LP denominators,
structure of its extreme points, or the randomized shift is used.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import gcd
from random import Random

from ...diagnostics.ferrers import Matrix, forest_curve


def ensure(flag, detail):
    if not flag:
        raise AssertionError(detail)


@dataclass(frozen=True)
class Problem:
    # Each point consumes (row, col). Each item has an interval of feasible points.
    costs: tuple
    items: tuple
    small: int  # minimum weight of a true cell, includes 0 if present


def problem(lengths, width, active):
    """Sorted Ferrers matrix and the corresponding interval instance."""
    rows = []
    weights = []
    corners = [(i, n) for i, n in enumerate(lengths) if n and (i == 0 or n > lengths[i-1])]
    costs = tuple((int(i > 0), int(n < width)) for i, n in corners)
    aggregates = Counter()
    w = iter(active)
    small = min(active, default=None)
    for i, n in enumerate(lengths):
        rows.append([int(j < n) for j in range(width)])
        weights.append([0] * width)
        for j in range(n):
            mass = weights[-1][j] = next(w)
            indices = [p for p, (a, b) in enumerate(corners) if a <= i and b > j]
            l, r = min(indices), max(indices)
            ensure(indices == list(range(l, r+1)), "noninterval hit pattern")
            aggregates[l, r] += mass
    ensure(next(w, None) is None, "too many weights")
    items = tuple(sorted(((r, l, x) for (l, r), x in aggregates.items() if x)))
    return rows, weights, Problem(costs, items, small)


@lru_cache(None)
def alternatives(task):
    """All cost-value pairs without DP; compute unions by interval membership."""
    out = {}
    for bits in product((0, 1), repeat=len(task.costs)):
        row = sum(bit * u[0] for bit, u in zip(bits, task.costs, strict=True))
        col = sum(bit * u[1] for bit, u in zip(bits, task.costs, strict=True))
        value = sum(mass for r, l, mass in task.items if any(bits[l:r+1]))
        out[row, col] = max(out.get((row, col), 0), value)
    return tuple((a, b, v) for (a, b), v in sorted(out.items()))


def integer_values(roots):
    merged = {(0, 0): 0}
    curves = []
    for task in roots:
        local = alternatives(task)
        bound = max(r+c for r, c, _ in local)
        curves.append([max(w for r, c, w in local if r+c <= b) for b in range(bound+1)])
        cur = {}
        for (r, c), w in merged.items():
            for a, b, v in local:
                cur[r+a, c+b] = max(cur.get((r+a, c+b), 0), v+w)
        merged = cur
    n, m = max(r for r, _ in merged), max(c for _, c in merged)
    values = [[0] * (m+1) for _ in range(n+1)]
    for i in range(n+1):
        for j in range(m+1):
            values[i][j] = max(merged.get((i, j), 0), values[i-1][j] if i else 0,
                               values[i][j-1] if j else 0)
    total = [max(v for (r, c), v in merged.items() if r+c <= k) for k in range(n+m+1)]
    ensure(forest_curve(curves) == total, "scalar forest implementation")
    return values, total


def normalized(p, q, den):
    if not den or p*den < 0 or q*den < 0:
        return None
    d = gcd(gcd(abs(p), abs(q)), abs(den))
    return abs(p)//d, abs(q)//d, abs(den)//d


def candidate_prices(values, i, j, doubled):
    # Neighbor lower bounds suggest two-dimensional supporting prices.
    # Additional prices may be tried when necessary; validity is always
    # certified directly on the original relaxed constraints below.
    lines = {(1, 0, 0), (0, 1, 0)}
    for di, dj in product((-1, 0, 1), repeat=2):
        if 0 <= i+di < len(values) and 0 <= j+dj < len(values[0]) and (di or dj):
            lines.add((2*di, 2*dj, 2*values[i+di][j+dj] - doubled))
    for (u, v, a), (x, y, b) in combinations(sorted(lines), 2):
        point = normalized(a*y-b*v, u*b-x*a, u*y-x*v)
        if point is None:
            continue
        p, q, den = point
        if all(r*p+c*q >= t*den for r, c, t in lines):
            yield point


def all_prices(roots):
    # Full fallback over all intersections of local equal-profit lines and axes.
    lines = {(1, 0, 0), (0, 1, 0)}
    for task in roots:
        for (r, c, w), (u, v, z) in combinations(alternatives(task), 2):
            lines.add((r-u, c-v, w-z))
    for (u, v, a), (x, y, b) in combinations(sorted(lines), 2):
        point = normalized(a*y-b*v, u*b-x*a, u*y-x*v)
        if point is not None:
            yield point


def certificate(roots, p, q, den):
    """Construct a dual without assuming the candidate is an exact optimum.

    For each interval e, subtract up to its weight as pi_e from every
    feasible point. Remaining weight is lambda_e. Residual point budgets
    are nonnegative, so nu_i can be zero. All prices have denominator den.
    """
    subtotal = 0
    for root in roots:
        room = [p*u+q*v for u, v in root.costs]
        for r, l, weight in root.items:
            paid = min(weight*den, min(room[l:r+1]))
            for j in range(l, r+1):
                room[j] -= paid
            subtotal += weight*den - paid
        ensure(all(x >= 0 for x in room), "negative capacity in dual")
    return subtotal


def midpoint(curve, i):
    return max(2*curve[i], curve[i-1] + curve[i+1]) if 0 < i < len(curve)-1 else 2*curve[i]


def obstruction(roots, values, i, j, gap2, counter):
    """Find the two coupled roots from LP prices, independently of any LP solver."""
    p = values[i+1][j] - values[i-1][j]
    q = values[i][j+1] - values[i][j-1]
    options = []
    for root in roots:
        scored = {}
        for s in range(1 << len(root.costs)):
            r = sum(a for k,(a,b) in enumerate(root.costs) if s>>k & 1)
            c = sum(b for k,(a,b) in enumerate(root.costs) if s>>k & 1)
            gain = sum(m for h,l,m in root.items if s>>l & ((1<<(h-l+1))-1))
            scored[s,r,c] = 2*gain-p*r-q*c
        best = max(scored.values())
        options.append([x for x,y in scored.items() if y == best])
    for b, root in enumerate(roots):
        for (s,r,c), (t,u,v) in product(options[b], repeat=2):
            if (r-u,c-v) != (1,-1):
                continue
            for a, choices in enumerate(options):
                if a == b:
                    continue
                for (_,x,y), (_,z,w) in product(choices, repeat=2):
                    if (x-z,y-w) != (1,1):
                        continue
                    sums = {(0,0)}
                    for d, others in enumerate(options):
                        if d != a and d != b:
                            sums = {(h+f,l+g) for h,l in sums for _,f,g in others}
                    if (i+1-r-x,j-c-y) not in sums:
                        continue
                    # Normalize the two choices by alternate coloring.
                    order = sorted(k for h in (s,t) for k in range(len(root.costs)) if h>>k & 1)
                    ensure(len(order)%2 == 0 and len(order)==len(set(order)), "shared conflict corner")
                    ensure(root.costs[order[0]]==(0,1) and root.costs[order[-1]]==(1,0), "endpoints")
                    charge = Counter()
                    for h,l,mass in root.items:
                        interval = tuple(k for k,item in enumerate(order) if l <= item <= h)
                        charge[interval] += mass
                    for k in range(len(order)-1):
                        ensure(charge[k,k+1] >= gap2, ("weak junction", order, k))
                    alpha, beta = charge[len(order)-1,], charge[0,]
                    ensure(max(i,j)*gap2 + i*alpha + j*beta <= values[i][j], "endpoint charge")
                    counter["junctions"] += len(order)-1
                    counter["max_conflict_points"] = max(counter["max_conflict_points"],len(order))
                    counter["verified_conflicts"] += 1
                    return
    raise ArithmeticError(("strict gap without conflict", roots, i, j))


def check_forest(roots, counter, ferrers=True):
    values, total = integer_values(roots)
    n, m = len(values)-1, len(values[0])-1
    mu = min((a.small for a in roots if a.small is not None), default=0)
    cache = {}

    def dual(r, c, target, point):
        p, q, den = point
        if point not in cache:
            cache[point] = certificate(roots, p, q, den)
        raw = p*r + q*c + cache[point]
        ensure(2*raw >= target*den, ("unsound primal or dual", roots, r, c, point))
        return 2*raw == target*den

    transposed = list(zip(*values, strict=True))
    for curve in [*values, *transposed, total]:
        for i in range(len(curve)-3):
            ensure(curve[i]+curve[i+3] <= curve[i+1]+curve[i+2], ("two-step", roots, curve))
            counter["two_step"] += 1
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            twice = midpoint(row, j)
            ensure(midpoint(transposed[j], i) == twice, ("cross", roots, i, j))
            if not any(dual(i, j, twice, p) for p in candidate_prices(values, i, j, twice)):
                counter["price_fallbacks"] += 1
                ensure(any(dual(i, j, twice, p) for p in all_prices(roots)), ("no certificate", roots, i, j))
            counter["dual_pairs"] += 1
            gap2 = twice - 2*v
            if gap2:
                counter["strict"] += 1
                ensure(i*j > 0 and max(i, j)*gap2+(i+j)*mu <= v, ("sharp gap", roots, i, j))
                if ferrers:
                    obstruction(roots, values, i, j, gap2, counter)
                counter["ratio_tight"] += int(max(i,j)*gap2 == v)
                counter["mass_tight_positive"] += int(mu > 0 and max(i,j)*gap2 + (i+j)*mu == v)
    # One shared price. Use a slope of the predicted envelope. It is not
    # accepted until checked against the raw interval LP inequalities.
    for i in range(len(total)):
        twice = midpoint(total, i)
        price2 = 0 if i+1 == len(total) else midpoint(total, i+1) - twice
        ensure(price2 >= 0 and dual(i, 0, twice, (price2, price2, 2)), ("scalar", roots, i))
        counter["dual_scalar"] += 1
    counter["forests"] += 1
    counter["price_witnesses"] += len(cache)
    return values


def check_candidate(data):
    rows, weights, task = data
    m = Matrix(rows, weights)
    values = set()
    for plan in m.plans():
        used, gain = set(), 0
        for yes, cr, cc in m.leaves(plan):
            for i, j in product(cr, cc):
                ensure((i, j) not in used, "overlap")
                used.add((i, j))
                if yes:
                    ensure(rows[i][j], "incorrect acceptance")
                    gain += weights[i][j]
        ensure(gain == plan.value and len(used) == len(rows)*len(rows[0]), "value")
        values.add((plan.rows, plan.cols, plan.value))
    ensure(values == set(alternatives(task)), ("candidate turn DP", data))


def exact_families(counter):
    # All sorted 2x2 supports, all binary weights on positive cells, up to
    # three independent roots. Deduplicate only identical interval encodings.
    registry = {}
    for lengths in combinations_with_replacement(range(3), 2):
        for w in product((0, 1), repeat=sum(lengths)):
            data = problem(lengths, 2, w)
            check_candidate(data)
            counter["binary_roots"] += 1
            registry[data[2]] = True
    counter["distinct_binary_roots"] = len(registry)
    for count in (1, 2, 3):
        for roots in combinations_with_replacement(registry, count):
            check_forest(roots, counter)
    shapes = []
    for lengths in combinations_with_replacement(range(4), 3):
        data = problem(lengths, 3, [1] * sum(lengths))
        check_candidate(data)
        shapes.append(data[2])
    counter["uniform_roots"] = len(shapes)
    for roots in combinations_with_replacement(shapes, 3):
        check_forest(roots, counter)


def seeded(counter):
    rng = Random(191201)
    for _ in range(120):
        task = []
        for _ in range(rng.randint(1, 5)):
            n, m = rng.randint(1, 8), rng.randint(1, 8)
            d = sorted(rng.randint(0, m) for _ in range(n))
            w = [rng.randrange(20) for _ in range(sum(d))]
            data = problem(d, m, w)
            check_candidate(data)
            task.append(data[2])
        check_forest(task, counter)


def general(counter):
    """No Ferrers endpoints. Both payment sets may be arbitrary intervals.

    Use zero for the private-cell term, which requires a separate argument.
    """
    rng = Random(345010)
    for _ in range(180):
        roots = []
        for _ in range(rng.randint(1, 4)):
            n = rng.randint(1, 7)
            intervals = [(i,j) for i in range(n) for j in range(i,n)]
            row, col = [rng.choice(intervals+[(0,-1)]) for _ in (0,1)]
            costs = tuple((int(row[0] <= i <= row[1]), int(col[0] <= i <= col[1]))
                          for i in range(n))
            items = tuple(sorted((j,i,rng.randint(0,20)) for i,j in intervals))
            roots.append(Problem(costs, items, 0))
        check_forest(roots, counter, ferrers=False)


def sharp(counter):
    # Uniform cells and strictly positive masses. A single (1,1) point,
    # single-axis root and conflicting two-point root suffice for each pair.
    for r, c in product(range(1, 9), repeat=2):
        for mu, overlap in ((0, 2), (1, 1), (2, 11), (5, 17)):
            A = problem((0, 1), 2, [overlap+2*mu])[2]
            B = problem((1, 2), 2, [mu, overlap, mu])[2]
            U = (problem((0, 1), 1, [overlap+mu]) if r >= c
                 else problem((1,), 2, [overlap+mu]))[2]
            # The minimum atom in the unit case is witnessed by an actual grid.
            if mu == overlap == 1:
                A = problem((0, 1, 1, 1), 2, [1]*3)[2]
                U = (problem((0, 2), 2, [1, 1]) if r >= c
                     else problem((1, 1), 2, [1, 1]))[2]
            forest = [A]*min(r,c)+[U]*abs(r-c)+[B]
            value = check_forest(forest, counter)
            v = value[r][c]
            twice = midpoint(value[r], c)
            ensure(twice-2*v == overlap and v == overlap*max(r,c)+(r+c)*mu, ("sharp", r, c))
            counter["sharp_cases"] += 1


def long_conflicts(counter):
    """Realize 2t alternating points by compressing unit-mass Ferrers layers."""
    for t in range(1,7):
        n = 2*t
        unit = 1 << (n-1)
        # One nonempty corner; the positive rectangle has this many unit cells.
        A = Problem(((1,1),), ((0,0,5*unit//2),), 1)
        B = Problem(tuple((int(i>0),int(i+1<n)) for i in range(n)),
                    tuple((r,l,unit<<(r-l)) for r in range(n) for l in range(r+1)),1)
        values = check_forest((A,B), counter)
        full_mass = (2**n-1)**2
        npositive = sum(w for _,_,w in B.items)
        ensure(npositive < full_mass, "full grid size")
        expect = npositive-(t-1)*unit
        ensure(values[t][t]==expect and midpoint(values[t],t)==2*expect+unit//2,
               ("uniform long example", t))
        counter["long_examples"] += 1


def run():
    counts = Counter()
    wider = Counter()
    exact_families(counts)
    seeded(counts)
    sharp(counts)
    long_conflicts(counts)
    general(wider)
    return dict(ferrers=dict(counts), general=dict(wider))


if __name__ == "__main__":
    print(run())
