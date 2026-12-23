"""Real-graph reference for the exploratory outside-mask refinement.

Each prefix slot is fixed as either a low token or m. Two Boolean flags
enforce the maximum low token (cut) and the outside-mask membership.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import psutil

from . import domains, layout, real, real_dp
from .real_dp import ROOT, PRECISIONS, MAX_SECONDS, MAX_MEMORY, _min_edges, _hash
from ..phase3c.checker import load_official


def _classes(row):
    q, m, n, low, outside, cut, pattern = row
    if not (0 <= q <= m and 0 < n <= 3-(q < m) and outside == 1
            and 0 <= pattern < 8 and pattern.bit_count() == n and 0 <= cut < m
            and low == sorted(set(low)) and all(0 <= t < m for t in low)
            and layout.cardinality(row) > 0):
        raise ValueError("invalid R refinement")
    # bit 0 means the cut was attained, bit 1 means a low token outside S.
    inside = set(low)
    options = {}
    for t in range(cut+1):
        flag = int(t == cut) + 2*int(t not in inside)
        options.setdefault(flag, []).append(t)
    return [options if pattern & (1<<i) else {0: [m]} for i in range(3)] + [{0: [q]}]


def _witness(h, paths, classes, m, j, expected):
    dp = {0: (0, ())}
    for i, edges in enumerate(classes):
        nxt = {}
        for flag, tokens in edges.items():
            def pair(t):
                d = paths[i][t][m] - paths[i][t][j]
                return h[i][t][int(d >= 0)]*d, t
            add, t = min(map(pair, tokens))
            for key, (cost, prefix) in dp.items():
                target = key | flag
                item = cost+add, prefix+(t,)
                if target not in nxt or item < nxt[target]:
                    nxt[target] = item
        dp = nxt
    hi, x = dp[3]
    if hi != expected or hi > 0:
        raise ArithmeticError("R refinement witness")
    return x, j


def bound(table, row):
    nums, _, logits, _ = table
    v = len(nums)
    q, m, n, low, outside, cut, pattern = row
    if not (0 <= m < v and len(nums[0]) == 4):
        raise ValueError("refinement requires K=4, m in vocabulary")
    if n == 0:
        if (cut, pattern) != (-1, 0):
            raise ValueError("refinement sentinel")
        return real_dp.bound(table, row[:5])
    classes = _classes(row)
    h, paths = nums[q], logits[q]
    dp = {0: (1, [0]*(2*v))}
    for i, edges in enumerate(classes):
        nxt = {}
        for flag, tokens in edges.items():
            costs = _min_edges(h[i], paths[i], m, tokens)
            for key, (count, state) in dp.items():
                target = key | flag
                ways = count*len(tokens)
                vals = [x+y for x, y in zip(costs, state, strict=True)]
                if target in nxt:
                    prev_count, prev = nxt[target]
                    ways += prev_count
                    vals = [min(x,y) for x,y in zip(vals,prev,strict=True)]
                nxt[target] = ways, vals
        dp = nxt
    count, values = dp[3]
    if count != layout.cardinality(row):
        raise ArithmeticError("R refinement census")
    lo = min(values[:m]+values[m+1:v])
    hi = min(values[v:v+m]+values[v+m+1:])
    if hi < lo:
        raise ArithmeticError("R refinement inverted interval")
    witness = None
    if hi <= 0:
        j = min((j for j in range(v) if j != m), key=lambda j: values[v+j])
        witness = _witness(h, paths, classes, m, j, hi)
    return lo, hi, witness


def run(seed, output):
    names = ("real_refine.py", "layout.py", "real_dp.py", "real.py", "domains.py",
             "../phase3c/checker.py", "../phase3c/propose.py", "../phase3c/arithmetic.py")
    hashes = {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in names}
    start = perf_counter()
    w = load_official(seed)
    groups = layout.rows(seed, "refine")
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
                 inputs={s:sum(layout.cardinality(g) for g,r in zip(groups,signs,strict=True) if r==s)
                         for s in (-1, 0, 1)})
    if sum(stats["inputs"].values()) != sum(domains.size(g) for g in domains.groups(seed, "out")):
        raise ArithmeticError("R refined domain")
    if any(sha256((ROOT/p).read_bytes()).hexdigest() != h for p,h in hashes.items()):
        raise RuntimeError("source changed during R audit")
    json.dumps([signs,stats], separators=(",", ":"))
    report = dict(seed=seed, timings={"refine":perf_counter()-start}, stats={"refine":stats},
                  sources=hashes, seconds_budget=MAX_SECONDS, memory_budget=MAX_MEMORY,
                  python=sys.version.split()[0], refine=signs)
    data = gzip.compress(json.dumps(report, separators=(",", ":")).encode("ascii"), mtime=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(data)
    print(seed, stats["groups"], stats["inputs"], report["timings"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=domains.SEEDS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.seed, args.out or ROOT/"results"/f"real-refine-{args.seed}.json.gz")
