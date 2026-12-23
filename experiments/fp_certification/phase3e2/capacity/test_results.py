"""Regression tests on inherited proofs and independently replayable receipts."""
from hashlib import sha256
from itertools import product
import gzip
import json
from pathlib import Path
import unittest

from .rankcheck import all_masks, balanced, rank
from .terminal import overlay, residual


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def _read(path):
    return json.loads(path.read_bytes())


def _value(tokens):
    a, b, c, q = tokens
    return ((64 * a + b) * 64 + c) * 64 + q


class OverlayTests(unittest.TestCase):
    def test_inherited_half_is_permanent(self):
        axes = [[0, 1], [0, 1], [2], [2]]
        left = [[0], [0, 1], [2], [2]]
        right = [[1], [0, 1], [2], [2]]
        inherited = [[0, 0, axes, 0, 1, 4],
                     [0, 1, left, 0, 0, 2], [0, 1, right, 0, 0, 2]]
        self.assertEqual(list(residual(inherited, 1)), [])
        with self.assertRaises(ValueError):
            list(residual(inherited[:-1], 1))
        inherited[0][4] = 0
        self.assertEqual(list(residual(inherited, 1)), [(0, 1, left, 2), (0, 2, right, 2)])

    def test_fresh_overlay_partitions(self):
        axes = [[0, 1], [0, 1], [2], [2]]
        cells = [(0, axes, [[0, 1], [2, 3], [4], [5]], 2)]
        records = [[0, 0, axes, 0, 0, 4]]
        for a, b, c, d in product((-2, 0, 3), repeat=4):
            edge = [[v, v, 0] for v in (a, b, c, d, 0, 0)]
            pos, neg, counts = overlay(cells, edge, records, threshold=1,
                                       depth=0, keep_negative=True)
            selected = [s for _, group in pos for s in product(*group)]
            rejected = [s for _, group in neg for s in product(*group)]
            expected = {s for s in product(*axes) if (a, b)[s[0]] + (c, d)[s[1]] >= 1}
            self.assertEqual(expected, set(selected))
            self.assertEqual(counts["accepted"], len(expected))
            self.assertCountEqual(selected + rejected, product(*axes))


class ResultTests(unittest.TestCase):
    def test_pinned_receipts_and_sources(self):
        receipts = {
            "geometry.json": "7dc23cba5ff1aae3e40066a0fdde0a2bb4d18ceff3bd7f17e2c2eff7d2040979",
            "postcheck.json": "aeda1483d85ba5a96238e67c7ea9f7c810251810930318af025c8976e96f2a25",
            "rank.json": "77b4de2ba29dd00653e91166b42dfe1f5a346fe9e075d95593254696c644de49",
            "retrospective/summary.json": "f8d4cd18252d76f86596687cd04cf42ff6b0567af99819d5f721e86822a6eaaf"
        }
        for file, digest in receipts.items():
            raw = (RESULTS / file).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), digest, file)
            for path, marker in json.loads(raw).get("sources", {}).items():
                self.assertEqual(sha256((HERE / path).read_bytes()).hexdigest(), marker)
        self.assertEqual(_read(RESULTS / "rank.json")["source_sha256"],
                         sha256((HERE / "rankcheck.py").read_bytes()).hexdigest())
        self.assertEqual(_read(RESULTS / "geometry.json")["geometry_sha256"],
                         sha256((HERE / "geometry.py").read_bytes()).hexdigest())

    def test_gain_witnesses(self):
        archive = RESULTS / "retrospective"
        replay = _read(RESULTS / "postcheck.json")
        total = 0
        roster = set()
        for item in replay["models"]:
            key = (item["panel"], item["seed"])
            self.assertNotIn(key, roster)
            roster.add(key)
            name = "-".join(map(str, key))
            receipt = _read(archive / (name + ".json"))
            data = gzip.decompress((archive / (name + ".json.gz")).read_bytes())
            self.assertEqual(sha256(data).hexdigest(), receipt["evidence_sha256"])
            used = set()
            for box in item["rectangles"]:
                members = [_value(t) for t in product(*box["axes"])]
                self.assertEqual(sorted(members), box["positive_members"])
                self.assertEqual(len(set(members)), len(members))
                self.assertFalse(used.intersection(members))
                self.assertGreater(box["min_ticks40"], 0)
                used.update(members)
            self.assertEqual(len(used), item["stats"]["new_inputs"])
            self.assertEqual(len(used), receipt["shadow_audit"]["signal_union_gain"])
            total += len(used)
        self.assertEqual(len(roster), replay["totals"]["all"]["models"])
        self.assertEqual(total, replay["totals"]["all"]["new_inputs"])

    def test_nonzero_diagonal_rank_argument(self):
        for n in range(2, 5):
            for a in all_masks(n):
                d = [(1 << n) - 1 - row for row in a]
                r = rank(d)
                self.assertGreaterEqual(sum(row.bit_count() for row in d), balanced(n, r))
                self.assertLessEqual(r, rank(a) + 1)
        # The complement-rank assumption can fail on a sharp example.
        a = [2, 1, 3]
        d = [7 - row for row in a]
        self.assertEqual((rank(a), rank(d)), (2, 3))
        self.assertEqual(sum(row.bit_count() for row in d), balanced(3, 2))


if __name__ == "__main__":
    unittest.main()
