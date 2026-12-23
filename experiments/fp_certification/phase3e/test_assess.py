"""No training or writes. Synthetic geometry and a historical development cross-check."""
from copy import deepcopy
import gzip
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fp_certification.phase3e import assess as a
from experiments.fp_certification.phase3c.checker import load_official
from experiments.fp_certification.phase3d2.forest import leaves


P = Path(__file__).resolve().parents[1]


def fixture():
    roots = [((3, 3, 3, [0, 1], 0, -1, -1), [], [], 8, -1, -1000)]
    both = [0, 1]
    rows = [
        [0, 0, [both, both, both, [3]], 0, 0, 8, -10**11, -10**10],
        [0, 1, [[0], both, both, [3]], 0, 1, 4, -20, 10],
        [0, 1, [[1], both, both, [3]], 1, 1, 4, 100, 100],
        [0, 2, [[0], [0], both, [3]], 1, 1, 2, 20, 40],
        [0, 2, [[0], [1], both, [3]], 0, 0, 2, -10**11, -10**10],
        [0, 3, [[0], [1], [0], [3]], 1, 1, 1, 200, 205],
        [0, 3, [[0], [1], [1], [3]], 0, 0, 1, -10**11, -10**10],
    ]
    return roots, dict(records=rows, proofs=[[1, [dict(rival=2)]]])


def mock_replay(data, failure=()):
    roots, _ = fixture()
    near = np.array([a._id(0, 1, 1, 3)], np.uint32)
    population = a._domain(roots, a._ids(failure), near)
    model = SimpleNamespace(kernel=SimpleNamespace(scores={3: [[0]*64]*4}))
    flags = dict(uniform=True, coupled=False, ranged=True, weighted=True, mixed=False)
    detail = dict(old_sign=-1, rivals=[2], cases=4)
    with patch.object(a, "_exact", return_value=(flags, detail)), patch.object(a, "CAPS", (2, 4, 6)):
        return a._replay("signal", data, model, {}, population, a.DOMAIN-8,
                         0, a.DOMAIN-len(failure), 1)[0]


class AssessmentTests(unittest.TestCase):
    def test_residual_ids_and_counts(self):
        g = (2, 5, 2, [0, 1], 1, 4, 3)
        ids = set(a._coordinates(g, [0, 0, 5], [4, 4, 5]))
        self.assertEqual(ids, {a._id(i, j, 5, 2) for i, j in product(range(5), repeat=2)
                               if i == 4 or j == 4})
        roots, _ = fixture()
        with self.assertRaisesRegex(ValueError, "overlap"):
            a._domain(roots+roots, a._ids([]), a._ids([]))
        with self.assertRaisesRegex(ValueError, "common certificate"):
            a._domain(roots, a._ids([111111]), a._ids([]))
        for invalid in ([0, 0], [-1], [a.DOMAIN], [3, 2], [0.0]):
            with self.assertRaises(ValueError):
                a._ids(invalid)

    def test_inheritance_first_credit_ablations_and_caps(self):
        _, data = fixture()
        result = mock_replay(data)
        self.assertEqual([x["gain"] for x in result["levels"]], [0, 4, 2, 1, 1])
        self.assertEqual([x["gain"] for x in result["budgets"].values()], [4, 2, 1])
        last = result["levels"][4]
        self.assertEqual(last["gain_by_size"], {"4": 1})
        self.assertEqual(last["gain_multi"], 1)
        self.assertEqual(last["gain_low"], 1)
        self.assertEqual(last["gain_pp"], 100/a.DOMAIN)
        self.assertEqual(last["missed_reduction_low"], 1)
        self.assertEqual(last["mixed_total"], a.DOMAIN-1)
        self.assertEqual(last["half_over_mixed_multi"], 1)
        self.assertEqual(last["uniform_total"], a.DOMAIN)
        self.assertEqual(last["coupled_total"], a.DOMAIN-1)
        self.assertEqual(last["ranged_total"], a.DOMAIN)

    def test_invalid_membership_or_dropped_evidence(self):
        _, data = fixture()
        with self.assertRaisesRegex(ArithmeticError, "non-strict"):
            mock_replay(data, [a._id(0, 0, 0, 3)])
        tampered = deepcopy(data)
        tampered["records"][2][2][0] = [0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            mock_replay(tampered)
        with self.assertRaisesRegex(ValueError, "sibling"):
            mock_replay(dict(records=data["records"][:-1], proofs=data["proofs"]))
        with self.assertRaisesRegex(ValueError, "gate and proof"):
            mock_replay(dict(records=data["records"], proofs=[]))

    def test_no_denominator_and_two_sided_pair(self):
        zero = np.empty((6, 0), np.int32)
        prof = a._profile(zero, np.array([], bool), a.DOMAIN, 0, a.DOMAIN, 0)
        self.assertIsNone(prof["missed_reduction_low"])
        self.assertIsNone(prof["missed_reduction"])
        res = a._pair(np.array([2, 0, 1, 4]), np.array([0, 1, 0, 3]),
                      np.array([1, 1, 0, 1], bool), 3)
        self.assertEqual((res["gained"],res["lost"],res["net"]), (2,1,1))
        self.assertEqual((res["gained_low"],res["lost_low"],res["net_low"]), (1,1,0))
        self.assertEqual(res["gained_by_size"], {"1":1,"2":1})
        self.assertEqual(res["lost_single"], 1)

    def test_development_17194_reproduces_original_audit(self):
        seed = 17194
        base = P / "phase3d2" / "results"
        original = json.loads((base/f"pilot-{seed}.json").read_bytes())
        decisions = {p:json.loads(gzip.decompress((base/f"{p}-{seed}.json.gz").read_bytes()))
                     for p in ("middle", "signal")}
        with np.load(P/"phase3d"/"results"/f"margins-{seed}.npz", allow_pickle=False) as data:
            ids,bins = data["ids"],data["bins"]
        result = a.assess(load_official(seed), leaves(seed), decisions, ids[bins==0], ids[(bins>0)&(bins<=4)])
        for policy in decisions:
            frozen = original["policies"][policy]["audit"]
            self.assertEqual(frozen["f0_strict"], result["strict"])
            for old, new in zip(frozen["levels"],result["policies"][policy]["levels"],strict=True):
                for key in ("base_total","half_total","base_missed","half_missed",
                            "gain","gain_multi","gain_single","inspected","groups"):
                    self.assertEqual(old[key], new[key])
                self.assertEqual(sum(old["gain_bins"][1:5]), new["gain_low"])
        self.assertEqual(result["exact"]["calls"], 95)
        self.assertEqual(result["exact"]["exact_positive"], 0)
        self.assertEqual(result["pairs"]["levels"][4]["net"], 1000)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
