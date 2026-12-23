"""Synthetic tests, independent of the trained models and their caches."""
import hashlib
import itertools
import unittest

import numpy as np

from verification.brute import direct_logits, path_logits, run


def synthetic(v=5, d=4):
    rng = np.random.default_rng(987)
    shapes = dict(E=(v, d), P=(4, d), U=(d, v), **dict.fromkeys("QKVO", (d, d)))
    return {k: rng.normal(size=shape) / d**0.5 for k, shape in shapes.items()}


class BruteTests(unittest.TestCase):
    def test_every_prediction_and_failure_group(self):
        for v in (5, 17):  # scalar and vectorized plus scalar tail
            w = synthetic(v)
            stats, bad = run(w, workers=2)
            x = np.asarray(list(itertools.product(range(v), repeat=4)))
            logits = direct_logits(w, x)
            np.testing.assert_allclose(path_logits(w, x), logits, rtol=0, atol=1e-12)
            pred = logits.argmax(1).astype(np.uint8)
            by_q = b"".join(hashlib.sha256(pred[q::v].tobytes()).digest() for q in range(v))
            self.assertEqual(stats["prediction_sha256"], hashlib.sha256(by_q).hexdigest())
            y = x.max(1)
            self.assertEqual(stats["correct"], int((pred == y).sum()))
            idx = np.arange(v**4)
            targets = logits[idx, y]
            logits[idx, y] = -np.inf
            margins = targets - logits.max(1)
            self.assertAlmostEqual(stats["margin_min"], margins.min())
            self.assertAlmostEqual(stats["margin_mean"], margins.mean())
            self.assertAlmostEqual(stats["margin_max"], margins.max())
            failed = np.flatnonzero(margins <= 0)
            self.assertEqual(stats["bad_ids"], failed.tolist())
            expected = np.zeros_like(bad)
            for a, b, c, q in x[failed].tolist():
                m = max(a, b, c, q)
                small = [t for t in (a,b,c) if t < m]
                key = (q, m, len(small))
                expected[key] = max(expected[key], m - max(small) if small else v)
            np.testing.assert_array_equal(bad, expected)

    def test_ties_and_precision(self):
        w = synthetic(v=2)
        w["U"].fill(0)
        stats, _ = run(w)
        self.assertEqual((stats["correct"], stats["strict_correct"], stats["ties"]), (1, 0, 16))
        self.assertEqual(stats["bad_ids"], list(range(16)))
        w["E"].fill(1)
        w["P"].fill(0)
        w["O"].fill(0)
        w["U"][0] = [1, 1 + 2**-40]
        stats, _ = run(w)
        self.assertEqual(stats["strict_correct"], 15)
        self.assertEqual(stats["audit"]["fp32_disagreements"], 16)
        self.assertEqual(stats["audit"]["fp64_disagreements"], 0)
        self.assertEqual(abs(stats["audit"]["closest"]["margin"]), 2**-40)

    def test_invalid_or_changed_inputs(self):
        w = synthetic()
        x = np.array([[0, 1, 2, 3]])
        before = direct_logits(w, x)
        w["P"][0, 0] += 1
        self.assertGreater(np.abs(before - path_logits(w, x)).max(), 1e-6)
        w["K"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            run(w)
        with self.assertRaises(ValueError):
            run(synthetic(v=65))
        with self.assertRaises(ValueError):
            run(dict(synthetic(), P=np.zeros((5, 4))))
        with self.assertRaises(ArithmeticError):
            run(dict(synthetic(), Q=np.eye(4)*1e5))


if __name__ == "__main__":
    unittest.main()
