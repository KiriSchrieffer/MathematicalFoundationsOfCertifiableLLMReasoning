"""Strict JSON proof format. Offline replay never imports the proposal code."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from .checker import (FORMAT, GRAPH, RULE, MAX_BYTES, LB_BITS, Invalid, Kernel,
                      Unresolved, group_size, require, validate, load_official)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def header(w):
    k, v, d = validate(w)
    # Binds decoded weights (including shapes), with +/-0 identified as in (F).
    return dict(format=FORMAT, graph=GRAPH, rule=RULE, shape=[k, v, d],
                unit_exponent=-LB_BITS, weight_sha256=sha256(canonical(w)).hexdigest())


def serialize(w, claims):
    return canonical(dict(header(w), groups=claims))


def _reject(value):
    raise Invalid(f"non-integer literal: {value!r}")


def _integer(s):
    require(len(s) <= 256, "oversized integer")
    return int(s)


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def parse(w, raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, "payload size or type")
    try:
        obj = json.loads(raw.decode("ascii"), parse_constant=_reject, parse_float=_reject,
                         parse_int=_integer, object_pairs_hook=_object)
        require(type(obj) is dict and "groups" in obj, "missing proof groups")
        groups = obj.pop("groups")
        require(canonical(obj) == canonical(header(w)), "model, graph or protocol mismatch")
    except (UnicodeError, json.JSONDecodeError, RecursionError) as err:
        raise Invalid("malformed proof") from err
    k, v, _ = obj["shape"]
    require(type(groups) is list and 0 < len(groups) <= k*v*(v+1)//2, "invalid group list")
    prev = None
    for row in groups:
        require(type(row) is list and len(row) == 5, "wrong group fields")
        q, m, n, S, branches = row
        size = group_size(k, v, q, m, n, S)
        require(prev is None or prev < (q, m, n), "duplicate or unordered group")
        prev = q, m, n
        require(type(branches) is list and 0 < len(branches) <= (k-1)*(1+len(S))+1,
                "invalid branch list")
        subtotal = 0
        last = None
        for branch in branches:
            require(type(branch) is list and len(branch) == 3, "wrong branch fields")
            M, count, lower = branch
            require(type(M) is int and (last is None or M > last), "duplicate or unordered maximum")
            require(type(count) is int and 0 < count <= size, "invalid multiplicity")
            require(type(lower) is list and len(lower) == v-1 and
                    all(type(t) is int and t > 0 for t in lower), "missing or nonpositive rival bound")
            subtotal += count
            last = M
        require(subtotal == size, "incomplete branch population")
    return groups


def read_gzip(path):
    with gzip.open(path, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "oversized proof")
    return raw


def verify(w, raw):
    """Accept only if every claim passes. No partial score is returned on error."""
    groups = parse(w, raw)
    model = Kernel(w)
    population = branches = 0
    weakest = None
    # Sorting by target label improves locality without changing group semantics.
    for q, m, n, S, submitted in sorted(groups, key=lambda row: row[1]):
        expected = model.evaluate(q, m, n, S)
        where = f"q={q},m={m},n={n}"
        require(set(expected) == {b[0] for b in submitted}, "maximum set mismatch " + where)
        for M, count, lower in submitted:
            actual_count, floors = expected[M]
            require(actual_count == count, "incorrect branch multiplicity " + where)
            for i, (claim, limit) in enumerate(zip(lower, floors, strict=True)):
                j = i + int(i >= m)
                if claim > limit:
                    raise Invalid(f"overstated bound {where}, M={M}, j={j}, claim={claim}, floor={limit}")
                if weakest is None or claim < weakest["ticks"]:
                    weakest = dict(q=q, m=m, n=n, maximum=M, rival=j, ticks=claim,
                                   exact_floor_ticks=limit)
            population += actual_count
            branches += 1
    domain = model.v**model.k
    require(0 < population <= domain, "inconsistent population")
    # A positive lower bound in weighted ticks is also an unweighted bound
    # after dividing by min(K,2^24). Keep integer numerator/denominator.
    return dict(status="verified", **header(w), proof_sha256=sha256(raw).hexdigest(),
                groups=len(groups), branches=branches, rival_checks=branches*(model.v-1),
                certified=population, domain=domain, weakest_claim=weakest,
                margin_lower=[weakest["ticks"], min(model.k, 1 << 24) << LB_BITS])


def main():
    parser = argparse.ArgumentParser(description="Replay one certificate against a pinned official Max-of-4 archive")
    parser.add_argument("seed", type=int)
    parser.add_argument("file", type=Path, help="gzip-compressed certificate JSON")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(load_official(args.seed), read_gzip(args.file)), indent=2))
    except (Unresolved, OverflowError) as err:
        print(json.dumps(dict(status="unresolved", reason=str(err))), file=sys.stderr)
        return 2
    except (ValueError, ArithmeticError, OSError, EOFError) as err:
        print(json.dumps(dict(status="rejected", reason=str(err))), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
