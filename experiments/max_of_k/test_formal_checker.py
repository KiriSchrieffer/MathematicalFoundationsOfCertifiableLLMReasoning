"""Exercise exact coverage and rejected claims through the checker byte API."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
from itertools import product
import json
import unittest

if __package__:
    from .formal_checker import check
else:
    from formal_checker import check


def encoded(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def toy_model() -> dict:
    # The three proxy classes win near weighted means 0, 1, and 2. Giving
    # high tokens greater weight separates these cases for length up to five.
    return {
        "vocab": 3,
        "scale": 65536,
        "score_ticks": [[-3, 0, 3], [0, 4, 8], [-6, -3, 0]],
        "skip": [[0, -10, -40] for _ in range(3)],
        "value": [[0, 0, 0], [1, 20, 40], [0, 40, 80]],
    }


def group(
    method: str,
    key: tuple[int, int, int],
    *,
    eps: int = 1,
    margin: int = 3,
) -> dict:
    maximum, _, _ = key
    result = {"key": list(key), "competitors": [c for c in range(3) if c != maximum]}
    if method == "C":
        result.update(eps_units=eps, margin_units=margin)
    return result


def certificate(model: bytes, method: str, length: int, groups: list[dict]) -> dict:
    result = {
        "format": "max-of-k-v2",
        "method": method,
        "model_sha256": hashlib.sha256(model).hexdigest(),
        "length": length,
        "groups": groups,
    }
    if method == "C":
        result.update(left=[[0], [1], [2]], right=[[0, 20, 40]])
    return result


def logits(model: dict, sequence: tuple[int, ...]) -> tuple[Fraction, ...]:
    """Compute normalized logits directly for one input, in quantized units."""
    query = sequence[-1]
    weights = [Fraction(2) ** model["score_ticks"][query][token] for token in sequence]
    normalizer = sum(weights)
    return tuple(
        model["skip"][query][cls]
        + sum(weight * model["value"][token][cls] for weight, token in zip(weights, sequence))
        / normalizer
        for cls in range(model["vocab"])
    )


def signature(method: str, sequence: tuple[int, ...]) -> tuple[int, int, int]:
    maximum = max(sequence)
    if method == "B":
        return maximum, sequence[-1], sum(token < maximum for token in sequence[:-1])
    return maximum, sequence[-1], sequence.index(maximum)


class FormalCheckerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = toy_model()
        self.model_bytes = encoded(self.model)

    def test_partial_certificates_have_exact_coverage(self) -> None:
        cases = [("B", (2, 1, 1), 4), ("C", (2, 1, 0), 3)]
        for method, key, expected in cases:
            with self.subTest(method=method):
                proof = certificate(self.model_bytes, method, 3, [group(method, key)])
                self.assertEqual(check(self.model_bytes, encoded(proof)), expected)

    def test_group_counts_match_exhaustive_oracle_for_lengths_3_to_5(self) -> None:
        vocab = self.model["vocab"]
        for length in (3, 4, 5):
            counts = {"B": Counter(), "C": Counter()}
            for sequence in product(range(vocab), repeat=length):
                output = logits(self.model, sequence)
                maximum = max(sequence)
                self.assertTrue(
                    all(output[maximum] > output[c] for c in range(vocab) if c != maximum),
                    msg=f"oracle must have a strict margin for {sequence}: {output}",
                )
                for method, histogram in counts.items():
                    histogram[signature(method, sequence)] += 1

            for method, histogram in counts.items():
                with self.subTest(length=length, method=method):
                    groups = [group(method, key) for key in sorted(histogram)]
                    proof = certificate(self.model_bytes, method, length, groups)
                    self.assertEqual(check(self.model_bytes, encoded(proof)), vocab**length)
                    for key, expected in histogram.items():
                        proof["groups"] = [group(method, key)]
                        self.assertEqual(
                            check(self.model_bytes, encoded(proof)),
                            expected,
                            msg=f"wrong cardinality for method {method}, K={length}, group {key}",
                        )

    def test_proof_is_bound_to_original_model_bytes(self) -> None:
        for method in ("B", "C"):
            with self.subTest(method=method):
                proof = certificate(self.model_bytes, method, 3, [group(method, (0, 0, 0))])
                self.assertEqual(check(self.model_bytes, encoded(proof)), 1)
                with self.assertRaisesRegex(ValueError, "model_sha256"):
                    check(self.model_bytes + b"\n", encoded(proof))

    def test_c_rejects_understated_residual(self) -> None:
        claim = group("C", (1, 1, 0), eps=1, margin=3)
        proof = certificate(self.model_bytes, "C", 3, [claim])
        self.assertEqual(check(self.model_bytes, encoded(proof)), 2)
        claim["eps_units"] = 0
        with self.assertRaisesRegex(ValueError, "residual"):
            check(self.model_bytes, encoded(proof))

    def test_c_checks_integer_margin_at_exact_boundary(self) -> None:
        # The only input is (0, 0, 0). Its proxy margin against class 1 is
        # exactly ten. Token 1 would have a residual but is outside this group.
        claim = group("C", (0, 0, 0), eps=0, margin=10)
        proof = certificate(self.model_bytes, "C", 3, [claim])
        self.assertEqual(check(self.model_bytes, encoded(proof)), 1)
        claim["margin_units"] = 11
        with self.assertRaisesRegex(ValueError, "proxy margin"):
            check(self.model_bytes, encoded(proof))

    def test_missing_competitor_cannot_hide_wrong_prediction(self) -> None:
        model = toy_model()
        model["skip"][0] = [0, -10, 1]
        output = logits(model, (0, 0, 0))
        self.assertGreater(output[0], output[1])
        self.assertLess(output[0], output[2])
        model_bytes = encoded(model)
        for method in ("B", "C"):
            with self.subTest(method=method):
                claim = group(method, (0, 0, 0), eps=0, margin=1)
                proof = certificate(model_bytes, method, 3, [claim])
                with self.assertRaisesRegex(ValueError, "margin"):
                    check(model_bytes, encoded(proof))
                claim["competitors"] = [1]
                with self.assertRaisesRegex(ValueError, "all other classes"):
                    check(model_bytes, encoded(proof))

    def test_tie_is_rejected_despite_favorable_tie_break(self) -> None:
        model = toy_model()
        model["skip"][0] = [0, -10, 0]
        output = logits(model, (0, 0, 0))
        self.assertEqual(output[0], output[2])
        self.assertEqual(output.index(max(output)), 0)
        model_bytes = encoded(model)
        for method in ("B", "C"):
            with self.subTest(method=method):
                proof = certificate(
                    model_bytes, method, 3, [group(method, (0, 0, 0), eps=0, margin=1)]
                )
                with self.assertRaisesRegex(ValueError, "margin"):
                    check(model_bytes, encoded(proof))

    def test_c_rejects_margin_equal_to_twice_the_residual(self) -> None:
        proof = certificate(
            self.model_bytes, "C", 3, [group("C", (1, 1, 0), eps=1, margin=2)]
        )
        with self.assertRaisesRegex(ValueError, "greater than 2"):
            check(self.model_bytes, encoded(proof))

    def test_duplicate_groups_are_rejected(self) -> None:
        for method in ("B", "C"):
            with self.subTest(method=method):
                claim = group(method, (0, 0, 0))
                proof = certificate(self.model_bytes, method, 3, [claim, claim])
                with self.assertRaisesRegex(ValueError, "duplicate group"):
                    check(self.model_bytes, encoded(proof))

    def test_impossible_groups_with_in_range_keys_are_rejected(self) -> None:
        for method, key in product(("B", "C"), ((0, 0, 1), (2, 1, 2))):
            with self.subTest(method=method, key=key):
                proof = certificate(self.model_bytes, method, 3, [group(method, key)])
                with self.assertRaisesRegex(ValueError, "empty .* group"):
                    check(self.model_bytes, encoded(proof))


if __name__ == "__main__":
    unittest.main()
