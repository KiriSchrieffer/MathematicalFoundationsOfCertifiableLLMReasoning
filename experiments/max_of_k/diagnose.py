"""Compare exact Max-of-K group coverage under rank and residual-bound ablations.

Run with a directory holding the three frozen model JSON files. This tool
reads the model tables and computes counts, not performance measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from checker import _allowed_tokens, _matrix, _object


SEEDS = (17, 29, 43)
LENGTHS = (3, 4, 5)
RANKS = (3, 4, 5)
SCALE = 65536
RULES = {
    "projection_only_diagnostic": (
        "The rounded rank proxy has positive grouped margin without a residual "
        "penalty. This is not a certificate for the original model."
    ),
    "group_uniform_2eps_plus_1": (
        "Subtract 2*group_epsilon+1 from every contrast before weighting. "
        "Require the minimum adjusted numerator to be nonnegative."
    ),
    "pilot_group_uniform_strict": (
        "Subtract 2*group_epsilon from every contrast before weighting. "
        "Require the minimum adjusted numerator to be strictly positive."
    ),
    "pair_uniform_one_sided_strict": (
        "For each target and competitor subtract max(0, max(E_competitor-E_target)) "
        "over the group's allowed tokens before weighting. Require strictly positive "
        "adjusted numerator. E is original value table minus proxy value table."
    ),
    "full_exact_strict": "The original value table has strictly positive grouped margin.",
}


def ranked_proxies(values: list[list[int]]) -> dict[int, list[list[int]]]:
    """Use the pilot's SVD scale and factor rounding, then reconstruct exactly."""
    u, singular_values, vt = np.linalg.svd(np.asarray(values, dtype=float) / SCALE, full_matrices=False)
    proxies = {}
    for rank in RANKS:
        factor = np.sqrt(singular_values[:rank] * SCALE)
        left = np.rint(u[:, :rank] * factor).astype(np.int64).tolist()
        right = np.rint(factor[:, None] * vt[:rank]).astype(np.int64).tolist()
        proxies[rank] = [
            [sum(row[i] * right[i][c] for i in range(rank)) for c in range(len(values))]
            for row in left
        ]
    return proxies


def first_max_groups(vocab: int, length: int):
    for maximum in range(vocab):
        for last in range(maximum + 1):
            for first in range(length):
                allowed = _allowed_tokens(length, maximum, last, first)
                if all(allowed):
                    yield maximum, last, allowed


def grouped_minimum(terms: list[int], allowed: list[range]) -> int:
    return sum(min(terms[t] for t in tokens) for tokens in allowed)


def coverage(
    length: int,
    weights: list[list[int]],
    skip: list[list[int]],
    values: list[list[int]],
    proxy: list[list[int]],
    residuals: list[list[int]],
) -> dict:
    vocab = len(values)
    counts = {rule: {"groups": 0, "sequences": 0} for rule in RULES}
    group_count = sequence_count = 0
    token_errors = [max(map(abs, row)) for row in residuals]
    for maximum, last, allowed in first_max_groups(vocab, length):
        group_size = math.prod(map(len, allowed))
        group_count += 1
        sequence_count += group_size
        tokens = set().union(*allowed)
        epsilon = max(token_errors[t] for t in tokens)
        correct = dict.fromkeys(RULES, True)
        for competitor in range(vocab):
            if competitor == maximum:
                continue
            skip_contrast = skip[last][maximum] - skip[last][competitor]
            proxy_margin = [
                row[maximum] - row[competitor] + skip_contrast for row in proxy
            ]
            exact_margin = [
                row[maximum] - row[competitor] + skip_contrast for row in values
            ]
            pair_loss = max(0, max(residuals[t][competitor] - residuals[t][maximum] for t in tokens))
            query_weights = weights[last]
            contrast_and_loss = {
                "projection_only_diagnostic": (proxy_margin, 0),
                "group_uniform_2eps_plus_1": (proxy_margin, 2 * epsilon + 1),
                "pilot_group_uniform_strict": (proxy_margin, 2 * epsilon),
                "pair_uniform_one_sided_strict": (proxy_margin, pair_loss),
                "full_exact_strict": (exact_margin, 0),
            }
            for rule, (contrast, loss) in contrast_and_loss.items():
                if not correct[rule]:
                    continue
                # Table-unit +1 already enforces a strictly positive original margin.
                threshold = 0 if rule == "group_uniform_2eps_plus_1" else 1
                minimum = grouped_minimum(
                    [weight * (margin - loss) for weight, margin in zip(query_weights, contrast)],
                    allowed,
                )
                correct[rule] = minimum >= threshold
        if any(correct[rule] for rule in RULES if rule != "projection_only_diagnostic") and not correct["full_exact_strict"]:
            raise AssertionError("a certificate covers a group without a positive exact margin")
        for rule, accepted in correct.items():
            if accepted:
                counts[rule]["groups"] += 1
                counts[rule]["sequences"] += group_size
    if sequence_count != vocab**length:
        raise AssertionError("the first-maximum partition does not cover every sequence")
    return {"length": length, "groups": group_count, "sequences": sequence_count, "coverage": counts}


def diagnose_model(path: Path) -> dict:
    raw = path.read_bytes()
    model = _object(raw, "model")
    vocab = model.get("vocab")
    if type(vocab) is not int or vocab <= max(RANKS):
        raise ValueError(f"model vocabulary must be an integer greater than {max(RANKS)}")
    if type(model.get("scale")) is not int or model["scale"] != SCALE:
        raise ValueError(f"model scale must be the integer {SCALE}")
    ticks = _matrix(model, "score_ticks", vocab, vocab)
    if any(not -20 <= entry <= 20 for row in ticks for entry in row):
        raise ValueError("score ticks must be in [-20, 20]")
    weights = [[1 << (entry - min(row)) for entry in row] for row in ticks]
    skip = _matrix(model, "skip", vocab, vocab)
    values = _matrix(model, "value", vocab, vocab)
    rank_reports = {}
    for rank, proxy in ranked_proxies(values).items():
        residuals = [
            [actual - estimate for actual, estimate in zip(row, proxy_row)]
            for row, proxy_row in zip(values, proxy)
        ]
        rank_reports[str(rank)] = {
            "global_epsilon_units": max(abs(entry) for row in residuals for entry in row),
            "by_length": {
                str(length): coverage(length, weights, skip, values, proxy, residuals)
                for length in LENGTHS
            },
        }
    return {
        "model": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "vocab": vocab,
        "table_scale": SCALE,
        "ranks": rank_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path, help="directory containing model-{17,29,43}.json")
    parser.add_argument("--output", type=Path, help="write JSON to a new file instead of standard output")
    args = parser.parse_args()
    try:
        report = {
            "schema": "max-of-k-coverage-diagnostics/v1",
            "partition": "maximum, last token, index of first maximum",
            "rules": RULES,
            "models": {
                str(seed): diagnose_model(args.result_directory / f"model-{seed}.json")
                for seed in SEEDS
            },
        }
        output = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output is None:
            print(output)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output + "\n")
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"diagnostic failed: {exc}\n")


if __name__ == "__main__":
    main()
