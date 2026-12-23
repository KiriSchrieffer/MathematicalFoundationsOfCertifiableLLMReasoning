"""R only. Independent signed integer DP, using real.tables outward enclosures.

For each competitor take the minimum of the numerator over exactly the
specified input group. The positive normalizer need not be evaluated to
certify its sign. No floating model, candidate decision or FP branch enters.
"""
import argparse
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys
from time import perf_counter

import psutil

from . import domains, real
from ..phase3c.checker import load_official

ROOT = Path(__file__).resolve().parent
PRECISIONS = (128, 256, 512, 1024)
MAX_SECONDS = 300
MAX_MEMORY = 4 * 1024**3


def _classes(group, k):
    q, m, n, low, outside = group
    if not (0 <= q <= m and 0 <= n <= k-1-(q < m) and outside in (0, 1)
            and low == sorted(set(low)) and all(0 <= t < m for t in low)
            and (n or not (low or outside)) and domains.size(group, k) > 0):
        raise ValueError("invalid R group")
    edges = []
    if n < k-1:
        edges.append((0, 0, (m,)))
    if low and n:
        edges.append((1, 0, low))
    if outside:
        inside = set(low)
        edges.append((1, 1, [t for t in range(m) if t not in inside]))
    return edges


def _min_edges(h, path, m, tokens):
    # Concatenate two vectors of minima. Multiplication by a negative logit
    # difference reverses the exponential endpoints.
    lo = hi = None
    for t in tokens:
        row = path[t]
        a, b = h[t]
        target = row[m]
        if lo is None:
            lo, hi = [], []
            for y in row:
                diff = target-y
                lo.append((a if diff >= 0 else b)*diff)
                hi.append((b if diff >= 0 else a)*diff)
        else:
            for j, y in enumerate(row):
                diff = target-y
                u = (a if diff >= 0 else b)*diff
                v = (b if diff >= 0 else a)*diff
                if u < lo[j]:
                    lo[j] = u
                if v < hi[j]:
                    hi[j] = v
    return lo+hi


def _witness(h, paths, q, m, n, outside, classes, j, expected):
    """Backtrack a rival and concrete input with a nonpositive upper bound."""
    states = {(0, 0): (0, ())}
    for i in range(len(h)):
        nxt = {}
        for l, o, tokens in (classes if i < len(h)-1 else [(0, 0, (q,))]):
            def endpoint(t):
                diff = paths[i][t][m] - paths[i][t][j]
                return diff*h[i][t][int(diff >= 0)], t
            add, token = min(map(endpoint, tokens))
            for (count, hit), (cost, prefix) in states.items():
                if count + l <= n:
                    key = count+l, hit | o
                    choice = cost+add, prefix+(token,)
                    if key not in nxt or choice < nxt[key]:
                        nxt[key] = choice
        states = nxt
    upper, x = states[n, outside]
    if upper != expected or upper > 0:
        raise ArithmeticError("R witness error")
    return x, j


def bound(table, group):
    """Return (lower, upper, witness), endpoints in units 2^-sum_of_shifts."""
    nums, _, logits, _ = table
    q, m, n, _, outside = group
    v = len(nums)
    if not 0 <= m < v:
        raise ValueError("invalid R target")
    k = len(nums[q])
    classes = _classes(group, k)
    h, paths = nums[q], logits[q]
    base = _min_edges(h[-1], paths[-1], m, (q,))
    states = {(0, 0): (1, base)}
    for i in range(k-1):
        nxt = {}
        for l, o, tokens in classes:
            cost = _min_edges(h[i], paths[i], m, tokens)
            for (count, hit), (multiplicity, prev) in states.items():
                used = count+l
                if not (n-(k-2-i) <= used <= n):
                    continue
                key = used, hit | o
                ways = multiplicity*len(tokens)
                value = [x+y for x, y in zip(cost, prev, strict=True)]
                if key in nxt:
                    prior, best = nxt[key]
                    ways += prior
                    value = [min(x,y) for x,y in zip(value, best, strict=True)]
                nxt[key] = ways, value
        states = nxt
    ways, vals = states[n, outside]
    full = comb(k-1, n)*m**n
    if ways != domains.size(group, k) or not 0 < ways <= full:
        raise ArithmeticError("R group count")
    lower = min(vals[:m]+vals[m+1:v])
    upper = min(vals[v:v+m]+vals[v+m+1:])
    if lower > upper:
        raise ArithmeticError("R inverted interval")
    witness = None
    if upper <= 0:
        j = min((j for j in range(v) if j != m), key=lambda j: vals[v+j])
        witness = _witness(h, paths, q, m, n, outside, classes, j, upper)
    return lower, upper, witness


def _hash(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()


def partition(seed, name):
    start = perf_counter()
    w = load_official(seed)
    groups = domains.groups(seed, name)
    signs = [0]*len(groups)
    pending = list(range(len(groups)))
    stats = dict(groups_sha256=_hash(groups), weight_sha256=_hash(w), precisions={},
                 witnesses={}, minimum_group_lower=None)
    process = psutil.Process()
    peak = 0
    reason = None

    def stop():
        nonlocal peak, reason
        mem = process.memory_info()
        peak = max(peak, getattr(mem, "peak_wset", mem.rss))
        if peak > MAX_MEMORY:
            reason = "memory"
        elif perf_counter()-start >= MAX_SECONDS:
            reason = "time"
        return bool(reason)

    for bits in PRECISIONS:
        if not pending or stop():
            break
        build = perf_counter()
        table = real.tables(w, bits)
        shift = table[1]+table[3]
        info = stats["precisions"][bits] = dict(shift_exp=table[1], shift_logits=table[3],
                                               table_s=perf_counter()-build, evaluated=0)
        for index in pending:
            if stop():
                break
            lo, hi, witness = bound(table, groups[index])
            if stop():
                break
            info["evaluated"] += 1
            if lo > 0:
                signs[index] = 1
                prior = stats["minimum_group_lower"]
                if prior is None or lo << prior["shift"] < prior["numerator"] << shift:
                    stats["minimum_group_lower"] = dict(index=index, numerator=lo, shift=shift)
            elif hi <= 0:
                signs[index] = -1
                stats["witnesses"][index] = dict(x=witness[0], j=witness[1], upper=hi, shift=shift)
        del table
        pending = [i for i in pending if signs[i] == 0]
    stats.update(unresolved=pending, limit=reason, peak_process_bytes=peak,
                 groups={s:signs.count(s) for s in (-1, 0, 1)},
                 inputs={s:sum(domains.size(g) for g,r in zip(groups, signs, strict=True) if r == s)
                         for s in (-1, 0, 1)})
    # Charge the per-partition result encoding to its budget.
    json.dumps([signs, stats], separators=(",", ":"))
    return signs, stats, perf_counter()-start


def run(seed, output):
    hashes = {p:sha256((ROOT / p).read_bytes()).hexdigest()
              for p in ("real_dp.py", "real.py", "domains.py", "../phase3c/checker.py",
                        "../phase3c/propose.py", "../phase3c/arithmetic.py")}
    report = dict(seed=seed, timings={}, stats={}, sources=hashes, seconds_budget=MAX_SECONDS,
                  memory_budget=MAX_MEMORY, python=sys.version.split()[0])
    for name in domains.PARTS:
        status, stats, elapsed = partition(seed, name)
        report[name] = status
        report["stats"][name] = stats
        report["timings"][name] = elapsed
        print(seed, name, stats["inputs"], elapsed, flush=True)
    if any(sha256((ROOT/p).read_bytes()).hexdigest() != h for p,h in hashes.items()):
        raise RuntimeError("source changed during R audit")
    data = gzip.compress(json.dumps(report, separators=(",", ":")).encode("ascii"), mtime=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=domains.SEEDS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.seed, args.out or ROOT/"results"/f"real-{args.seed}.json.gz")
