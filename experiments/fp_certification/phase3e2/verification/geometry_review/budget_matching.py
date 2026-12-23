"""Sharp minimax loss for two independent split budgets. Uniform inputs.

The formula, explicit construction and direct enumeration below are independent
of the historical scalar optimizer except for final cross-checks.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from random import Random

from ... import rectangles as candidate
from ..matrix import check


def need(ok, info):
    if not ok:
        raise AssertionError(info)


@lru_cache(None)
def q(s, k):
    if k <= 0 or s < 0:
        raise ValueError("invalid bin request")
    if k >= s:
        return s
    if k == 1:
        return s*s
    return min(i*i + q(s-i, k-1) for i in range(s+1))


def plan(m, n, s, r, c):
    if not all(type(t) is int for t in (m, n, s, r, c)) or min(m, n) < 1 or not (
        0 <= s <= min(m, n) and min(r, c) >= 0):
        raise ValueError("invalid shape, number of holes, or split budget")
    if s == 0:
        return 0, ("yes",)
    if r+c == 0:
        return m*n, ("no",)
    k = min(r, c, s)
    if k == 0:
        return s*(n if r else m), ("clean", 0 if r else 1)
    if r == c == 1:
        area, x = max(((m-s+i)*(n-i), i) for i in range(s+1))
        if m*n-area < s*s:
            return m*n-area, ("patch", x)
    if r == c or k == s:
        return q(s, k), ("groups", 0, 0, k)
    axis = int(c < r)
    size = (m, n)[axis]
    value, x = min((a*(a+size-s) + q(s-a, k), a) for a in range(1+s//(k+1)))
    return value, ("groups", axis, x, k)


def minimax(m, n, s, r, c):
    return plan(m, n, s, r, c)[0]


def closed(m, n, s, r, c):
    """Constant-operation formula, for previously validated integer arguments."""
    if not s:
        return 0
    if not r+c:
        return m*n
    if not r or not c:
        return s*(n if r else m)
    if r == c == 1:
        a = min(s, max(0, (n-m+s)//2))
        return min(s*s, m*n - (m-s+a)*(n-a))
    k = min(r, c)
    extra = (n if c < r else m) - s
    x = max(0, (s-k*(extra//2))//(k+1)) if r != c else 0
    a, b = divmod(s-x, k)
    return x*(x+extra) + k*a*a + b*(2*a+1)


def cuts(m, n, holes, r, c):
    """Budget-feasible strategy. This solver only consumes obstacle positions."""
    points = set()
    for i, j in holes:
        if type(i) is not int or type(j) is not int or not (0 <= i < m and 0 <= j < n):
            raise ValueError("not a grid point")
        points.add((i, j))
    s = len(points)
    _, desc = plan(m, n, s, r, c)
    if desc[0] in ("yes", "no"):
        return int(desc[0] == "yes")

    def child(axis, selected, left, right):
        return (axis, tuple(sorted(selected)), left, right)

    axis = 0 if desc[0] == "patch" else desc[1]
    N, M = ((m, n), (n, m))[axis]
    incidence = [set() for _ in range(N)]
    for a in points:
        incidence[a[axis]].add(a[1-axis])
    order = sorted(range(N), key=lambda i: (-len(incidence[i]), i))
    if desc[0] == "clean":
        good = tuple(i for i in order if not incidence[i])
        return child(axis, good, 1, 0) if good else 0

    def inspect(group):
        bad = set().union(*(incidence[t] for t in group))
        if not bad or len(bad) == M:
            return int(not bad)
        return child(1-axis, bad, 0, 1)

    if desc[0] == "patch":
        selected = order[s-desc[1]:]
        if not selected:
            return 0
        leaf = inspect(selected)
        return leaf if len(selected) == N else child(0, selected, leaf, 0)
    _, axis, x, k = desc
    counts = [x] + [((i+1)*(s-x))//k - (i*(s-x))//k for i in range(k)]
    groups = [order[s:]] + [[] for _ in range(k)]
    slots = sorted((len(groups[j])+h, j) for j, h in enumerate(counts) for _ in range(h))
    for i, (_, target) in zip(order[:s], slots, strict=True):
        groups[target].append(i)
    active = [block for block in groups if block]
    node = inspect(active[-1])
    for block in reversed(active[:-1]):
        node = child(axis, block, inspect(block), node)
    return node


def usage(tree):
    if type(tree) is int:
        return 0, 0
    ax, _, left, right = tree
    a, b = usage(left)
    d, e = usage(right)
    return a+d+int(ax == 0), b+e+int(ax == 1)


def _subsets(mask):
    side = (mask-1) & mask
    while side:
        if side < mask^side:
            yield side, mask^side
        side = (side-1) & mask


def exact_profiles(m, n, holes, row_mass=None, col_mass=None):
    """All axis-subset cuts, all payments, retaining only undominated outcomes."""
    masks = [0] * m
    for i, j in holes:
        masks[i] |= 1 << j

    @lru_cache(None)
    def frontier(u, v):
        if not any((u>>i)&1 and (v&row) for i, row in enumerate(masks)):
            return ((0, 0, 0),)
        rows = u.bit_count() if row_mass is None else sum(x for i,x in enumerate(row_mass) if u >> i & 1)
        cols = v.bit_count() if col_mass is None else sum(x for i,x in enumerate(col_mass) if v >> i & 1)
        losing = rows*cols
        out = {(0, 0): losing}
        for ax, keep in enumerate((u, v)):
            for a, b in _subsets(keep):
                lhs, rhs = (frontier(a, v), frontier(b, v)) if ax == 0 else (
                    frontier(u, a), frontier(u, b))
                for (x, y, h), (r, c, k) in product(lhs, rhs):
                    price = (x+r+1-ax, y+c+ax)
                    if k+h < out.get(price, losing):
                        out[price] = k+h
        small = []
        for (r, c), v in sorted(out.items()):
            if not any(b <= c and z <= v for _, b, z in small):
                small.append((r, c, v))
        return tuple(small)

    data = frontier((1 << m)-1, (1 << n)-1)
    frontier.cache_clear()
    return data


def optimum(curve, r, c):
    return min(h for x, y, h in curve if x <= r and y <= c)


def _tally(m, n, holes, r, c, target, match, counter):
    tree = cuts(m, n, iter(holes), r, c)
    x, y = usage(tree)
    cost, missing = check(m, n, iter(holes), tree)
    need(x+y == cost and x <= r and y <= c and missing <= target, ("tree", m, n, holes, r, c))
    if match:
        need(missing == target, ("matching", m, n, r, c, missing, target))
    counter["tree_checks"] += 1
    return missing


def at_shape(m, n, s, masks, counter):
    top = {(i, j): -1 for i, j in product(range(s+2), repeat=2)}
    for holes in masks:
        curve = exact_profiles(m, n, holes)
        matching = len({i for i, _ in holes}) == len({j for _, j in holes}) == s
        for r, c in top:
            v = optimum(curve, r, c)
            actual = minimax(m, n, s, r, c)
            bound = _tally(m, n, holes, r, c, actual, matching, counter)
            need(v <= bound and (not matching or v == actual), ("DP", m, n, s, holes, r, c))
            top[r, c] = max(top[r, c], v)
            counter["oracle_budgets"] += 1
        counter["placements"] += 1
    for (r, c), loss in top.items():
        need(loss == minimax(m, n, s, r, c), ("minimax", m, n, s, r, c, loss))
        counter["explicit_maxima"] += 1


def representatives(s):
    """One representative per row and column relabeling, ignoring isolated axes.

    Extending an orbit by an arbitrary single edge produces every orbit in the
    next level. New nonisolated rows and columns are placed last before
    canonicalization. The smaller side may be permuted exhaustively.
    """
    level = {()}
    for _ in range(s):
        nxt = set()
        for rows in level:
            width = max((x.bit_length() for x in rows), default=0)
            for i, j in product(range(len(rows)+1), range(width+1)):
                data = list(rows) + [0] * (i == len(rows))
                if data[i] >> j & 1:
                    continue
                data[i] |= 1 << j
                num = max(width, j+1)
                best = min(tuple(sorted(sum(1<<k for k,v in enumerate(order) if x>>v&1)
                                        for x in data)) for order in permutations(range(num)))
                nxt.add(best)
        level = nxt
    return [tuple((i,j) for i, row in enumerate(x) for j in range(s) if row >> j & 1)
            for x in sorted(level)]


def short(counter):
    # Exhaustive labelled placements. A separate orbit traversal addresses
    # larger residual arrays with inactive rows/columns in both orientations.
    for m, n in ((1, 5), (2, 4), (3, 3), (3, 4), (4, 3)):
        for s in range(min(m,n)+1):
            at_shape(m, n, s, combinations(product(range(m), range(n)), s), counter)
    for s in (3, 4, 5):
        shapes = ((s, s), (s, s+1), (s+1, s), (s+1, s+1)) if s < 5 else ((s, s+1),)
        masks = representatives(s)
        counter[f"orbits_{s}"] = len(masks)
        for m, n in shapes:
            at_shape(m, n, s, masks, counter)


def long(counter):
    # Equal total budget. Either both sides are balanced or the difference is
    # exactly one. Verify every unbalanced decomposition up to these dimensions.
    for m in range(1, 16):
        for n in range(1, 17):
            for s in range(min(m,n)+1):
                for b in range(2*s+3):
                    val = min(minimax(m, n, s, r, b-r) for r in range(b+1))
                    need(val == candidate.loss(m,n,s,b), ("total",m,n,s,b))
                    counter["scalar_envelopes"] += 1
    for s in range(1, 29):
        for offset in range(2*s+2):
            m, n = s+offset, s+offset+s%11
            for k in range(1, s+2):
                for r, c in ((k, k), (k+1, k), (k, k+1), (k+9, k), (k, k+9)):
                    need(closed(m,n,s,r,c)==minimax(m,n,s,r,c), ("closed",m,n,s,r,c))
                    counter["closed_checks"] += 1
                v, w, x = [candidate.loss(m,n,s,b) for b in (2*k, 2*k+1, 2*k+2)]
                need((v>w) == (offset < 2*((s-1)//k)), "even to odd improvement")
                need((w>x) == (offset > 0 and s>k), "odd to even improvement")
                counter["strict_steps"] += 2
    rng = Random(199309)
    for _ in range(1200):
        m, n = rng.randint(1, 54), rng.randint(1, 55)
        s = rng.randint(0, min(m,n))
        r, c = rng.randint(0, s+2), rng.randint(0, s+2)
        cap = minimax(m,n,s,r,c)
        for match in (True, False):
            holes = [(i, i) for i in range(s)] if match else [divmod(k,n) for k in rng.sample(range(m*n), s)]
            _tally(m,n,holes,r,c,cap,match,counter)
    # Regression for consuming a one-shot obstacle iterator at the first leaf.
    for bad in ([(1,0)], iter([(1,0)]), [(2,0)], [(-1,0)], [(0.0,0)], [(True,0)]):
        try:
            check(2,1,bad,(0,(0,),1,1))
        except ValueError:
            counter["invalid_rejected"] += 1
        else:
            raise AssertionError("bad obstacle stream was accepted")


def run():
    counts = Counter()
    short(counts)
    long(counts)
    # Four nonempty types plus one repeated all-clean row and column.
    blocks = [3,12,5,10]
    holes = [(i,j) for i,row in enumerate(blocks) for j in range(4) if row>>j&1]
    mass = [1,1,1,1,4]
    profile = exact_profiles(5,5,holes,mass,mass)
    example = [optimum(profile,r,3) for r in range(6)]
    need(example[4] > example[5] == 8, "nonmatching improvement")
    return dict(counts, fixed_pattern=dict(masks=blocks+[0]*4, column_budget=3, losses=example))


if __name__ == "__main__":
    print(run())
