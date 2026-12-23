"""Independent verification of finite support and table perturbation statements.

Only synthetic integer arrays are used. No model training, inference, or IDs.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import prod
from random import Random

import numpy as np

from ...rectangles import repair_cost
from ...cover import regions, code
from ..cover import verify


def need(flag, details):
    if not flag:
        raise AssertionError(details)


def nondominated(items):
    return tuple(sorted(a for a in items if not any(
        b != a and all(y <= x for x, y in zip(a,b,strict=True)) for b in items)))


def cube(counter):
    # Exact cost of each binary labeling of a 2 x 2 x 2 cube. No use of a
    # candidate perturbation construction while generating these ground costs.
    points = list(product(range(2), repeat=3))
    axis_mask = [sum(1<<j for j,t in enumerate(points) if t[i]) for i in range(3)]

    @lru_cache(None)
    def costs(active, positive):
        if not positive or positive == active:
            return ((0,0,0),)
        choices = set()
        for d, cut in enumerate(axis_mask):
            a, b = active&cut, active&~cut
            if not a or not b:
                continue
            for p, q in product(costs(a, positive&a), costs(b, positive&b)):
                choices.add(tuple(p[t]+q[t]+int(t==d) for t in range(3)))
        return nondominated(choices)

    bound = 1 << len(points)
    attainable = [costs(bound-1,s) for s in range(bound)]
    counter["support_tables"] = len(attainable)
    weights = (5, 0, 9, 3, 11, 2, 1, 7)
    mass = [sum(w for i,w in enumerate(weights) if t>>i&1) for t in range(bound)]
    maxcost = tuple(max(v[i] for options in attainable for v in options) for i in range(3))
    budgets = list(product(*(range(x+1) for x in maxcost)))
    capacity = {}
    for b in budgets:
        raw = [mass[s] if any(all(x <= y for x,y in zip(o,b)) for o in options) else 0
               for s, options in enumerate(attainable)]
        # Max over all submasks representing actual accepted sets.
        for j in range(8):
            for s in range(bound):
                if s>>j&1:
                    raw[s] = max(raw[s], raw[s^(1<<j)])
        capacity[b] = raw
    counter["budget_vectors"] = len(budgets)
    shifts = {}
    for shift in product(range(3), repeat=3):
        shifts[shift] = [(capacity[b], capacity[tuple(min(u+v,w) for u,v,w in
                         zip(b,shift,maxcost,strict=True))]) for b in budgets]
    cylinders = {}
    choices = list(range(8))
    for i,p in enumerate(points):
        for u in choices:
            chosen = [d for d in range(3) if u >> d & 1]
            columns = sum(1<<l for l,q in enumerate(points) if all(q[d] == p[d] for d in chosen))
            cylinders[i,u] = columns
        for k in range(4):
            loss = min(mass[cylinders[i,u]] for u in choices if u.bit_count() <= k)
            got = max(capacity[b][255^(1<<i)] for b in budgets if sum(b) <= k)
            need(got == mass[255]-loss, ("singleton identity", i, k))
            counter["singleton_equalities"] += 1
    for size in (1,2):
        for holes in combinations(range(8), size):
            holes_mask = sum(1<<i for i in holes)
            sources = [T for T in range(256) if T&holes_mask == holes_mask]
            for marks in product(choices, repeat=size):
                subsets = {points[i]: [j for j in range(3) if u>>j&1]
                           for i,u in zip(holes,marks,strict=True)}
                cost, charged = repair_cost((2,2,2), tuple(subsets), subsets)
                region = 0
                raw = 0
                for i,u in zip(holes,marks,strict=True):
                    region |= cylinders[i,u]
                    raw += cylinders[i,u].bit_count()
                need(charged == raw, "sum of cylinder sizes")
                need(cost == [sum(int(u>>d & 1) for u in marks) for d in range(3)], "axis costs")
                counter["repairs"] += 1
                counter["overlap"] += int(raw > region.bit_count())
                table = shifts[tuple(cost)]
                for T in sources:
                    S = T ^ holes_mask
                    loss = mass[T&region]
                    for before, after in table:
                        if after[S] < before[T]-loss:
                            raise ArithmeticError(("invalid transfer", T, S, subsets))
                counter["inequality_checks"] += len(sources)*len(table)


def exact_pure_costs(dims, holes):
    """Nondominated full-certificate payments in arbitrary small product spaces."""
    @lru_cache(None)
    def visit(axes):
        h = sum(all(mask>>x & 1 for x,mask in zip(point,axes,strict=True)) for point in holes)
        if h == 0 or h == prod(a.bit_count() for a in axes):
            return (tuple(0 for _ in dims),)
        choices = set()
        for i, a in enumerate(axes):
            sub = (a-1)&a
            while sub:
                if sub < (a^sub):
                    left = axes[:i]+(sub,)+axes[i+1:]
                    right = axes[:i]+(a^sub,)+axes[i+1:]
                    for u,v in product(visit(left), visit(right)):
                        choices.add(tuple(x+y+int(j==i) for j,(x,y) in enumerate(zip(u,v,strict=True))))
                sub = (sub-1)&a
        return nondominated(choices)
    result = visit(tuple((1<<x)-1 for x in dims))
    visit.cache_clear()
    return result


def matching(counter):
    for d, s in ((2,1), (2,2), (2,3), (2,4), (3,1), (3,2), (3,3), (4,1), (4,2), (5,1)):
        holes = [tuple([i]*d) for i in range(s)]
        dims = [s+1] * d
        result = exact_pure_costs(dims, holes)
        need(result == (tuple([s]*d),), ("full charge", d, s, result))
        counter["matched_domains"] += 1
    need(exact_pure_costs((2,2), [(0,0),(1,1)]) == ((1,2),(2,1)), "extra symbol is necessary")


def edges(counter):
    """F4 geometry only. Validated integer intervals, no H/N numerical code."""
    rng = Random(8740)
    for k, v, seed in product((2,3,4,5), (3,5,6), range(50)):
        axes = [sorted(rng.sample(range(v-1), rng.randint(1,v-1))) for _ in range(k-1)] + [[v-1]]
        indexes = []
        keys = 0
        for a in axes:
            indexes.append(list(range(keys, keys+len(a))))
            keys += len(a)
        cell = (seed,axes,indexes,v-1)
        center = np.array([[rng.randint(-32,32) for _ in range(v)] for _ in range(keys)],dtype=np.int64)
        penalties = np.array([[rng.randint(0,9) for _ in range(v)] for _ in range(keys)],dtype=np.int64)
        errors = np.array([[rng.randint(0,3) for _ in range(v)] for _ in range(k)],dtype=np.int64)
        lower = center - penalties
        reverse = -center - penalties
        alternate = lower.copy()
        for d, ids in enumerate(indexes):
            for idx in ids:
                for j in range(v):
                    eps = int(errors[d,j])
                    alternate[idx,j] += rng.randint(-eps, eps)
        packet, result = [], {}
        for leaf, verdict in regions(cell, lower, reverse):
            packet.append([code(leaf), "?" if verdict is None else verdict])
            for x in product(*leaf[1]):
                need(x not in result, "overlapping verdicts")
                result[x] = verdict
        # This stripped table API only consults vocabulary and length. Claims
        # are limited to positive/negative integer tests or "?". No H/N claims.
        shape = dict(E=range(v), P=range(k))
        check = verify(shape,[cell],lower,reverse,[packet])
        delta = errors.sum(axis=0)[:-1]
        p = n = 0
        for choice in product(*(range(len(t)) for t in axes)):
            x = tuple(axes[i][j] for i,j in enumerate(choice))
            addr = [indexes[i][j] for i,j in enumerate(choice)]
            test = lower[addr].sum(axis=0)[:-1]
            rev = reverse[addr].sum(axis=0)[:-1]
            actual = center[addr].sum(axis=0)[:-1]
            other = alternate[addr].sum(axis=0)[:-1]
            label = result[x]
            keep, fail = bool(all(test >= 16)), bool(any(rev >= 16))
            need(keep == (label == 0), "positive mismatch")
            need(fail == (label is not None and label < 0), "negative mismatch")
            if keep:
                need(all(actual > 0), "lower unsound")
                p += 1
            if fail:
                need(actual[-label-1] < 0 and rev[-label-1] >= 16, "reverse unsound")
                n += 1
            need((not all(test >= 16+delta) or all(other >= 16)) and
                 (not all(other >= 16) or all(test >= 16-delta)), "threshold band")
            counter["edge_atoms"] += 1
        need((p,n,len(result)) == (check["proved"],check["refuted"],check["inputs"]), "sum mismatch")
        counter["edge_cells"] += 1
        counter["edge_positive"] += p
        counter["edge_negative"] += n
        counter["edge_unknown"] += len(result)-p-n


def run():
    out = Counter()
    cube(out)
    matching(out)
    edges(out)
    return dict(out)


if __name__ == "__main__":
    print(run())
