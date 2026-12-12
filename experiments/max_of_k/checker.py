"""Verify grouped max-of-k certificates with Python's exact integer arithmetic.

The model's score is ln(2) times an integer tick. Multiplying a softmax
margin by the positive normalizer leaves an integer weighted sum when
the weights in each query row are scaled by that row's smallest tick.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(data: bytes, label: str) -> dict:
    try:
        result = json.loads(data, object_pairs_hook=_unique_object)
    except (RecursionError, ValueError) as exc:
        raise ValueError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{label} must be a JSON object")
    return result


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


def _allowed_tokens(length: int, maximum: int, last: int, first: int) -> list[range]:
    allowed = []
    for position in range(length):
        if position < first:
            tokens = range(maximum)
        elif position == first:
            tokens = range(maximum, maximum + 1)
        else:
            tokens = range(maximum + 1)
        if position == length - 1:
            tokens = range(last, last + 1) if last in tokens else range(0)
        allowed.append(tokens)
    return allowed


def check(model_bytes: bytes, proof: dict) -> int:
    """Return how many distinct sequences the proof covers, or raise ValueError."""
    if not isinstance(model_bytes, bytes):
        raise ValueError("model_bytes must contain the original model bytes")
    if not isinstance(proof, dict):
        raise ValueError("proof must be a JSON object")
    if proof.get("model_sha256") != hashlib.sha256(model_bytes).hexdigest():
        raise ValueError("model_sha256 does not match the model bytes")

    model = _object(model_bytes, "model")
    vocab = model.get("vocab")
    if type(vocab) is not int or vocab < 2:
        raise ValueError("vocab must be an integer of at least 2")
    scale = model.get("scale")
    if type(scale) is not int or scale != 65536:
        raise ValueError("scale must be the integer 65536")
    ticks = _matrix(model, "score_ticks", vocab, vocab)
    if any(not -20 <= tick <= 20 for row in ticks for tick in row):
        raise ValueError("score_ticks entries must be in [-20, 20]")
    skip = _matrix(model, "skip", vocab, vocab)
    values = _matrix(model, "value", vocab, vocab)

    length = proof.get("length")
    if type(length) is not int or not 2 <= length <= 5:
        raise ValueError("length must be an integer in [2, 5]")
    right = proof.get("right")
    if not isinstance(right, list) or not 1 <= len(right) < vocab:
        raise ValueError("rank must be at least 1 and less than vocab")
    rank = len(right)
    right = _matrix(proof, "right", rank, vocab)
    left = _matrix(proof, "left", vocab, rank)
    proxy = [
        [sum(row[k] * right[k][c] for k in range(rank)) for c in range(vocab)]
        for row in left
    ]
    token_errors = [
        max(abs(actual - approximate) for actual, approximate in zip(row, proxy_row))
        for row, proxy_row in zip(values, proxy)
    ]

    groups = proof.get("groups")
    if not isinstance(groups, list):
        raise ValueError("groups must be a list")
    seen = set()
    certified = 0
    for group in groups:
        if (
            not isinstance(group, list)
            or len(group) != 3
            or any(type(entry) is not int for entry in group)
        ):
            raise ValueError("each group must contain three integers")
        maximum, last, first = group
        if not (0 <= last <= maximum < vocab and 0 <= first < length):
            raise ValueError(f"group outside the token or position range: {group}")
        signature = tuple(group)
        if signature in seen:
            raise ValueError(f"duplicate group: {group}")
        seen.add(signature)

        allowed = _allowed_tokens(length, maximum, last, first)
        if not all(allowed):
            raise ValueError(f"empty group: {group}")
        eps = max(token_errors[token] for tokens in allowed for token in tokens)
        query_ticks = ticks[last]
        origin = min(query_ticks)
        weights = [1 << (tick - origin) for tick in query_ticks]
        for competitor in range(vocab):
            if competitor == maximum:
                continue
            constant = skip[last][maximum] - skip[last][competitor] - 2 * eps
            bound = sum(
                min(
                    weights[token] *
                    (proxy[token][maximum] - proxy[token][competitor] + constant)
                    for token in tokens
                )
                for tokens in allowed
            )
            if bound <= 0:
                raise ValueError(f"group {group} has no strict margin against class {competitor}")
        # The maximum, final token, and first maximum index are unique for any
        # sequence, so two distinct feasible signatures cannot overlap.
        certified += math.prod(len(tokens) for tokens in allowed)
    return certified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("proof", type=Path)
    args = parser.parse_args()
    try:
        certified = check(args.model.read_bytes(), _object(args.proof.read_bytes(), "proof"))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"certificate rejected: {exc}\n")
    print(f"Certified sequences: {certified}")


if __name__ == "__main__":
    main()
