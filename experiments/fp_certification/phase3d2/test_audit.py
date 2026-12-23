"""Synthetic counterexamples to double counting and malformed depth ledgers."""
from copy import deepcopy
import json
import unittest

from experiments.fp_certification.phase3d2 import audit


def block(depth, tokens, base, half, root=0):
    return [root, depth, [tokens, [4], [4], [4]], base, half, len(tokens)]


def replay(records, bins=(2, 3, 5, 0), roots=(0, 0, 0, 0)):
    ids = [audit._id(x, 4, 4, 4) for x in range(len(bins))]
    return audit._audit_rows(records, ids, roots, bins)


class AuditTests(unittest.TestCase):
    def setUp(self):
        # The half-ULP proof for {0,1} persists when only {0} passes F4 later.
        self.rows = [
            block(0, [0, 1], 0, 1), block(0, [2, 3], 0, 0),
            block(1, [2], 0, 1), block(1, [3], 0, 0),
            block(1, [1], 0, 0), block(1, [0], 1, 1),
        ]

    def test_inherited_credit_and_singletons(self):
        levels = replay(self.rows)
        self.assertEqual(len(levels), 5)
        first, last = levels[0], levels[-1]
        self.assertEqual(first["half_added"], 2)
        self.assertEqual(first["gain_multi"], 2)
        self.assertEqual(levels[1]["half_new"], 1)
        self.assertEqual(levels[1]["direct_gain_inputs"], 1)
        self.assertEqual(last["half_added"], 3)
        self.assertEqual(last["base_added"], 1)
        self.assertEqual(last["gain_bins"], [0, 0, 0, 1, 0, 1, 0, 0])
        self.assertEqual(last["gain_groups"], 2)
        self.assertEqual(last["gain_multi"], 1)
        self.assertEqual(last["gain_single"], 1)
        self.assertEqual(last["inspected"], 0)
        self.assertEqual(last["half_missed"], 0)
        json.dumps(levels, allow_nan=False)

    def test_omission_overlap_root_crossing_and_wrong_count(self):
        for i in range(len(self.rows)):
            with self.assertRaises(ValueError):
                replay(self.rows[:i] + self.rows[i+1:])
        for field, value in ((0, 1), (1, 5), (2, [[0,0],[4],[4],[4]]),
                             (2, [[1,2],[4],[4],[4]]), (3, True), (5, 1)):
            rows = deepcopy(self.rows)
            rows[0][field] = value
            with self.assertRaises(ValueError):
                replay(rows)
        # Same overall membership, but each child mixes two parents.
        with self.assertRaises(ValueError):
            replay(self.rows[:2] + [block(1, [0,2], 1, 1), block(1, [1,3], 1, 1)],
                   bins=(2,3,5,7))

    def test_bad_binary_split_and_stopped_parent(self):
        rows = [block(0, [0,1,2], 0, 0), block(0,[3],0,0)]
        with self.assertRaises(ValueError):
            replay(rows + [block(1,[0],1,1), block(1,[1],1,1), block(1,[2],1,1)])
        with self.assertRaises(ValueError):
            replay([block(0,[0,1,2],1,1),block(0,[3],0,0),block(1,[1],1,1)])

    def test_false_acceptance_and_missing_dominance(self):
        for base, half in ((0,1), (1,1)):
            bad = deepcopy(self.rows)
            bad[3][3:5] = [base, half]
            with self.assertRaises(ValueError):
                replay(bad)
        with self.assertRaises(ValueError):
            replay([block(0,[0],1,0)],bins=(1,),roots=(0,))

    def test_archived_roots(self):
        counts = {123: 50875, 17194: 22427, 1951: 145567}
        for seed,count in counts.items():
            ids, owners, bins, old_bins = audit._archive(seed)
            self.assertEqual(len(ids), count)
            self.assertEqual(len(set(ids)), count)
            self.assertEqual(len(owners), count)
            self.assertEqual(sum(old_bins), 64**4-count)
            self.assertGreater(bins.count(0), 0)
        self.assertEqual(sum(counts.values()), 218869)


if __name__ == "__main__":
    unittest.main()
