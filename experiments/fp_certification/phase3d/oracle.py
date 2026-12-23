"""Independent exhaustive checks of the fixed-point optimization, without DP."""
from collections import defaultdict
from itertools import combinations, product

from ..phase3c import arithmetic as fp
from ..phase3c.checker import load_official, require
from .layout import cardinality
from .tables import NAMES, Q


def _members(group):
    q, m, n, S, mode, cut, pattern = group
    alphabet = range(cut+1) if cut >= 0 else (range(m) if mode else S)
    for pos in combinations(range(3), n):
        if pattern >= 0 and sum(1 << i for i in pos) != pattern:
            continue
        for seq in product(alphabet, repeat=n):
            if cut >= 0 and max(seq, default=-1) != cut:
                continue
            if any(t not in S for t in seq) != bool(mode):
                continue
            x = [m,m,m,q]
            for i,t in zip(pos,seq,strict=True):
                x[i] = t
            yield tuple(x)


def _branches(rank, group):
    r = rank[group[0]]
    branches = defaultdict(list)
    for x in _members(group):
        pivot = max(r[x[0]],r[64+x[1]],r[128+x[2]],r[192])
        branches[int(pivot)].append(x)
    require(sum(map(len,branches.values())) == cardinality(group), "oracle population")
    return branches


def _select(rank, groups):
    # No verdict or ground truth influences the tiny-domain selection.
    small = [(i, cardinality(g)) for i,g in enumerate(groups) if 0 < cardinality(g) <= 100]
    require(len(small) >= 3, "expected at least three tiny groups")
    indices = set()
    for predicate in (lambda g,n: n == 1, lambda g,n: 2 <= n <= 8,
                      lambda g,n: n >= 9, lambda g,n: g[2] > 1 and n > 1):
        matches = [i for i,n in small if predicate(groups[i], n)]
        if matches:
            indices.add(matches[len(matches)//2])
    indices.add(max(small,key=lambda pair:pair[1])[0])
    # Select a multiple-pivot case, if the partition offers one.
    for i,n in small:
        if n > 1 and len(_branches(rank,groups[i])) > 1:
            indices.add(i)
            break
    for i,_ in small:
        if len(indices) >= 3:
            break
        indices.add(i)
    return sorted(indices)


def _hi(x,y):
    return -((-x*y)//Q)


def _min_prod(x,interval):
    return min(x*t for t in interval)//Q


def _max_prod(x,interval):
    return max(_hi(x,t) for t in interval)


def _branch(data, q, m, pivot, xs, w):
    # Build reachable slot choices from complete sequences, not edge classes.
    d = data["delta"].tolist()
    L = d[4][1]
    live = [[(i,t) for t in sorted({x[i] for x in xs})] for i in range(4)]
    keys = sum(live, [])
    h, weight, real, b, E = {}, {}, {}, {}, {}
    max_b_col, max_e_col, max_loss = 0, 0, 0
    for i,t in keys:
        bounds = data["bounds"][q,pivot,64*i+t if i<3 else 192].tolist()
        key = i,t
        h[key], weight[key] = bounds[:2], bounds[2:]
        real[key] = data["real"][q,i,t].tolist()
        b[key] = data["b"][m,i,t].tolist()
        E[key] = data["E"][m,i,t].tolist()
        for raw,a1,b1,e1 in zip(real[key], data["acol"][q].tolist(),
                                data["bcol"][i,t].tolist(), data["Ecol"][i,t].tolist(), strict=True):
            max_b_col = max(max_b_col, abs(b1), abs(b1+1))
            max_e_col = max(max_e_col, e1)
            max_loss = max(max_loss, abs(raw-a1-b1-2), abs(raw+1-a1-b1))
    wmax = sum(max(weight[k][1] for k in slot) for slot in live)
    eps = sum(max(abs(x-y) for k in slot for x in h[k] for y in weight[k]) for slot in live)
    drift = [sum(min(_min_prod(h[k][0],d[i])-weight[k][1] for k in slot) for i,slot in enumerate(live)),
             sum(max(_max_prod(h[k][1],d[i])-weight[k][0] for k in slot) for i,slot in enumerate(live))]
    uniform = _hi(wmax, max_loss+int(data["Ccol"][q].max())+_hi(L,max_e_col))
    uniform += _hi(eps+_hi(L,max(map(abs,drift))),max_b_col)
    answers = [[0]*64 for _ in range(4)]
    paths = [tuple(enumerate(x)) for x in xs]
    for j in range(64):
        if j == m:
            continue
        a,C = int(data["a"][q,m,j]),int(data["C"][q,m,j])
        terms, one = {}, {}
        for k in keys:
            di = d[k[0]]
            ctr = real[k][m]-real[k][j]
            one[k] = _max_prod(ctr+1-a,weight[k]) - _min_prod(b[k][j],h[k])
            terms[k] = (_min_prod(ctr-1,weight[k]),
                        _min_prod(_min_prod(a,di)+b[k][j],h[k]),
                        _max_prod(_max_prod(C,di)+E[k][j],h[k]),
                        _min_prod(_min_prod(a-C,di)+b[k][j]-E[k][j],h[k]))
        # Minima and maxima run over *complete* correlated paths separately.
        totals = [[sum(terms[k][j0] for k in path) for path in paths] for j0 in range(4)]
        answers[0][j] = min(totals[0]) - 2*uniform
        signed = sum(max(one[k] for k in slot) for slot in live)
        lo = min(0, min(b[k][j] for k in keys))*L//Q
        hi = _hi(max(0, max(b[k][j]+1 for k in keys)), L)
        signed += max(_hi(x,y) for x in drift for y in (lo,hi))
        signed += _hi(wmax,C+_hi(L,max(E[k][j] for k in keys)))
        answers[1][j] = min(totals[0]) - signed
        answers[2][j] = min(totals[1]) - max(totals[2])
        answers[3][j] = min(totals[3])

    # Additional independent scalar forward probes. Signs are enough for the
    # winning classes, since each of the two normalizers is strictly positive.
    probes = {xs[0], xs[-1]}
    for x in probes:
        logits = fp.forward(w, x)
        for j,y in enumerate(logits):
            if j != m and any(row[j] > 0 for row in answers):
                require(logits[m] > y, f"oracle false positive {x}, rival {j}")
    return answers, len(probes)


def check(tables, seed, part, groups, output):
    data = dict(zip(NAMES,tables,strict=True))
    require(output.shape == (4,len(groups),66), "expected all four unrounded result tables")
    w = load_official(seed)
    cases = []
    for index in _select(data["rank"], groups):
        group = groups[index]
        q,m = group[:2]
        branches = _branches(data["rank"],group)
        values = []
        probes = 0
        for pivot,xs in branches.items():
            result,num = _branch(data,q,m,pivot,xs,w)
            probes += num
            values.append(result)
        count = sum(map(len,branches.values()))
        for i in range(4):
            minima = [min(b[i][j] for b in values) for j in range(64)]
            expected = [count,len(branches),*minima]
            actual = output[i,index].tolist()
            if actual != expected:
                j = next(k for k,(x,y) in enumerate(zip(actual,expected,strict=True)) if x!=y)
                raise ArithmeticError(f"seed {seed} {part}[{index}] F{i+1} slot {j}: {actual[j]} vs {expected[j]}")
        cases.append(dict(index=int(index), inputs=count, branches=len(branches), probes=probes))
    return dict(groups=len(cases), inputs=sum(c["inputs"] for c in cases),
                branches=sum(c["branches"] for c in cases), checked_rival_bounds=len(cases)*4*63,
                scalar_probes=sum(c["probes"] for c in cases), cases=cases)
