"""Disjoint partitions. The final token q never contributes to the low count."""
from math import comb
from ..phase3c.propose import historical_groups

SEEDS = (123, 17194, 1951)
PARTS = ("in", "out", "full")


def size(g, k=4):
    q, m, n, low, outside = g
    ways = (m**n - len(low)**n) if outside else len(low)**n
    return comb(k-1, n)*ways


def groups(seed, partition):
    if partition not in PARTS or seed not in SEEDS:
        raise ValueError("unknown cohort or partition")
    legacy = {} if partition == "full" else {(q,m,n): S for q,m,n,S in historical_groups(seed)}
    result = []
    for q in range(64):
        for m in range(q, 64):
            for n in range(4-(q < m)):
                if not m and n:
                    continue
                key = q,m,n
                S = legacy.get(key, [])
                if partition == "full":
                    result.append((*key, list(range(m)) if n else [], 0))
                elif partition == "in" and key in legacy:
                    result.append((*key, S, 0))
                elif partition == "out" and ((n and len(S)<m) or (not n and key not in legacy)):
                    result.append((*key, S, int(n>0)))
    return result
