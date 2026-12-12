"""Independently verify version-2 max-of-k certificates with exact integers.

A sequence belongs to a unique group for each method. B indexes the number
of prefix tokens strictly below the maximum. C indexes its first occurrence.
Softmax weights have a common positive scale in each query row, so margin
comparisons use integer weighted sums without a floating-point division.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import comb, prod
from pathlib import Path


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant: {token}")


def _object(blob: bytes, label: str) -> dict:
    if not isinstance(blob, bytes):
        raise ValueError(f"{label} must be given as bytes")
    try:
        value = json.loads(blob, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _matrix(obj: dict, name: str, rows: int, columns: int) -> list[list[int]]:
    matrix = obj.get(name)
    if not isinstance(matrix, list) or len(matrix) != rows:
        raise ValueError(f"{name} must have {rows} rows")
    for row in matrix:
        if not isinstance(row, list) or len(row) != columns:
            raise ValueError(f"{name} rows must have {columns} columns")
        if any(type(entry) is not int for entry in row):
            raise ValueError(f"{name} entries must be integers")
    return matrix


def _first_max_sets(length: int, maximum: int, query: int, first: int) -> list[range]:
    allowed = []
    for position in range(length):
        if position == first:
            tokens = range(maximum, maximum + 1)
        else:
            tokens = range(maximum if position < first else maximum + 1)
        if position == length - 1:
            tokens = range(query, query + 1) if query in tokens else range(0)
        allowed.append(tokens)
    return allowed


def _count_group(
    length: int,
    key: tuple[int, int, int],
    competitors: list[int],
    weights: list[int],
    skip: list[int],
    value: list[list[int]],
) -> int:
    maximum, query, count = key
    prefix = length - 1
    if (maximum == 0 and count) or (query < maximum and count == prefix):
        raise ValueError(f"empty B group: {key}")
    for opponent in competitors:
        gap = skip[maximum] - skip[opponent]
        last = weights[query] * (gap + value[query][maximum] - value[query][opponent])
        fixed = weights[maximum] * (gap + value[maximum][maximum] - value[maximum][opponent])
        lower = last + (prefix - count) * fixed
        if count:
            # Every prefix position has the same contribution function. Any
            # choice of count positions can independently take its minimizing token.
            lower += count * min(
                weights[token] * (gap + value[token][maximum] - value[token][opponent])
                for token in range(maximum)
            )
        if lower <= 0:
            raise ValueError(f"B group {key} has no strict margin against class {opponent}")
    return comb(prefix, count) * maximum**count


def _reduced_group(
    length: int,
    key: tuple[int, int, int],
    group: dict,
    competitors: list[int],
    weights: list[int],
    skip: list[int],
    proxy: list[list[int]],
    token_errors: list[int],
) -> int:
    maximum, query, first = key
    allowed = _first_max_sets(length, maximum, query, first)
    if not all(allowed):
        raise ValueError(f"empty C group: {key}")
    eps = group.get("eps_units")
    margin = group.get("margin_units")
    if type(eps) is not int or eps < 0:
        raise ValueError(f"C group {key} must have nonnegative integer eps_units")
    if type(margin) is not int or margin <= 2 * eps:
        raise ValueError(f"C group {key} must have integer margin_units greater than 2 * eps_units")

    if max(token_errors[token] for tokens in allowed for token in tokens) > eps:
        raise ValueError(f"C group {key} understates the value residual")
    for opponent in competitors:
        gap = skip[maximum] - skip[opponent] - margin
        lower = sum(
            min(
                weights[token] * (gap + proxy[token][maximum] - proxy[token][opponent])
                for token in tokens
            )
            for tokens in allowed
        )
        if lower < 0:
            raise ValueError(f"C group {key} overstates the proxy margin against class {opponent}")
    return prod(map(len, allowed))


def check(model_bytes: bytes, proof_bytes: bytes) -> int:
    """Verify all listed groups and return their total cardinality."""
    model = _object(model_bytes, "model")
    proof = _object(proof_bytes, "proof")
    if proof.get("format") != "max-of-k-v2":
        raise ValueError("unsupported proof format")
    method = proof.get("method")
    if method not in ("B", "C"):
        raise ValueError("proof method must be B or C")
    if proof.get("model_sha256") != hashlib.sha256(model_bytes).hexdigest():
        raise ValueError("model_sha256 does not match the model bytes")
    length = proof.get("length")
    if type(length) is not int or not 2 <= length <= 5:
        raise ValueError("length must be an integer in [2, 5]")
    vocab = model.get("vocab")
    if type(vocab) is not int or vocab < 2:
        raise ValueError("vocab must be an integer of at least 2")
    scale = model.get("scale")
    if type(scale) is not int or scale != 65536:
        raise ValueError("scale must be the integer 65536")
    ticks = _matrix(model, "score_ticks", vocab, vocab)
    if any(not -20 <= tick <= 20 for row in ticks for tick in row):
        raise ValueError("score_ticks entries must be in [-20, 20]")
    weights = []
    for row in ticks:
        origin = min(row)
        weights.append([1 << (tick - origin) for tick in row])
    skip = _matrix(model, "skip", vocab, vocab)
    value = _matrix(model, "value", vocab, vocab)

    if method == "C":
        right = proof.get("right")
        if not isinstance(right, list) or not 1 <= len(right) < vocab:
            raise ValueError("rank must be at least 1 and less than vocab")
        rank = len(right)
        right = _matrix(proof, "right", rank, vocab)
        left = _matrix(proof, "left", vocab, rank)
        proxy = [
            [sum(row[k] * right[k][target] for k in range(rank)) for target in range(vocab)]
            for row in left
        ]
        token_errors = [
            max(abs(actual - approx) for actual, approx in zip(row, proxy_row))
            for row, proxy_row in zip(value, proxy)
        ]

    groups = proof.get("groups")
    if not isinstance(groups, list):
        raise ValueError("groups must be a list")
    seen = set()
    covered = 0
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("group must be an object")
        key = group.get("key")
        if not isinstance(key, list) or len(key) != 3 or any(type(item) is not int for item in key):
            raise ValueError("group key must contain three integers")
        maximum, query, index = key
        if not (0 <= query <= maximum < vocab and 0 <= index < length):
            raise ValueError(f"group key outside the token or position range: {key}")
        signature = (maximum, query, index)
        if signature in seen:
            raise ValueError(f"duplicate group: {key}")
        seen.add(signature)

        competitors = group.get("competitors")
        expected = [opponent for opponent in range(vocab) if opponent != maximum]
        if (
            not isinstance(competitors, list)
            or any(type(opponent) is not int for opponent in competitors)
            or competitors != expected
        ):
            raise ValueError(f"group {key} must list all other classes in ascending order")

        if method == "B":
            covered += _count_group(length, signature, competitors, weights[query], skip[query], value)
        else:
            covered += _reduced_group(
                length, signature, group, competitors, weights[query], skip[query], proxy, token_errors
            )
    return covered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("proof", type=Path)
    args = parser.parse_args()
    try:
        covered = check(args.model.read_bytes(), args.proof.read_bytes())
    except (ValueError, OSError) as exc:
        parser.exit(1, f"certificate rejected: {exc}\n")
    print(f"Certified sequences: {covered}")


if __name__ == "__main__":
    main()
