"""Boundary and archive checks for the independent F0 margin census."""
from fractions import Fraction
import json
import unittest

import numpy as np

from experiments.fp_certification.phase3d import margins as m


class MarginTests(unittest.TestCase):
    def test_decimal_cutoffs(self):
        exact = [Fraction(text) for text in m.UPPER]
        points = [-1.0, -0.0, 0.0, 2.0]
        for cut in exact:
            x = float(cut)
            points += [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]
        expected = [sum(Fraction(float(x)) > bound for bound in exact) for x in points]
        self.assertEqual(m.bins_of(points).tolist(), expected)

    def test_margin_evidence(self):
        for seed in m.SEEDS:
            with self.subTest(seed=seed):
                path = m.HERE / "results" / f"margins-{seed}.npz"
                info = json.loads(path.with_suffix(".json").read_text("utf8"))
                self.assertEqual(info["bins_sha256"], m.digest(path))
                self.assertEqual(info["build"]["driver_sha256"], m.digest(m.HERE/"margins.py"))
                self.assertEqual(info["build"]["source_sha256"], m.digest(m.SRC))
                self.assertEqual(info["build"]["f0_source_sha256"], m.digest(m.f0.SRC))
                self.assertEqual(info["build"]["f0_driver_sha256"], m.digest(m.f0.HERE/"exhaustive.py"))
                with np.load(path, allow_pickle=False) as data:
                    ids, bins = data["ids"], data["bins"]
                self.assertEqual((ids.dtype, bins.dtype), (np.uint32, np.uint8))
                self.assertTrue(np.all(ids[1:] > ids[:-1]))
                self.assertLess(ids[-1], 64**4)
                self.assertEqual(np.bincount(bins, minlength=8).tolist(), info["outside"]["counts"])
                self.assertEqual(len(ids) + sum(info["inside"]["counts"]), 64**4)
                failed = np.load(m.f0.OUTPUT/f"failed-{seed}.npy", allow_pickle=False)
                self.assertTrue(np.array_equal(ids[bins == 0], failed))

                # Recompute membership of all claimed outside IDs from raw masks.
                with np.load(m.checker.OLD/f"results/base/4-64-{seed}.npz", allow_pickle=False) as old:
                    mask = np.unpackbits(old["mask"], axis=-1).astype(bool)
                a, b, c, q = np.unravel_index(ids, (64,)*4)
                top = np.maximum.reduce([a, b, c, q])
                n = sum(x < top for x in (a, b, c))
                inside = (n != 0) | mask[q, top, 0, top]
                for t in (a, b, c):
                    inside &= (t == top) | mask[q, top, n, t]
                self.assertFalse(inside.any())
                certified = json.loads((m.f0.OUTPUT/f"verified-{seed}.json").read_text("utf8"))
                self.assertEqual(64**4-len(ids), certified["certified"])

                # Every recorded boundary and example must be replayable.
                weights = m.checker.load_official(seed)
                for identifier, rec in info["integer_checks"].items():
                    self.assertEqual(int(identifier), int(np.ravel_multi_index(rec["x"], (64,)*4)))
                    logits = m.fp.forward(weights, rec["x"])
                    target = logits.pop(max(rec["x"]))
                    delta = Fraction(target - max(logits), m.fp.ONE)
                    self.assertEqual(Fraction(rec["exact"]), delta)
                    pos = np.searchsorted(ids, int(identifier))
                    outside = pos < len(ids) and ids[pos] == int(identifier)
                    self.assertEqual(rec["outside"], outside)
                    if outside:
                        self.assertEqual(bins[pos], rec["bin"])


if __name__ == "__main__":
    unittest.main()
