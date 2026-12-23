"""Tests of proposal construction alone. Acceptance requires the checker."""
from collections import Counter
from itertools import product
import json
import unittest

from .propose import ONE, TICKS, propose


def toy():
    # The only contribution to each logit is the residual times its class ID.
    return dict(E=[[t*ONE] for t in range(4)], P=[[ONE], [0], [0], [-ONE]],
                Q=[[ONE]], K=[[ONE]], V=[[0]], O=[[0]], U=[[t*ONE for t in range(4)]])


class ProposalTests(unittest.TestCase):
    def test_branch_labels_counts_and_rivals_by_enumeration(self):
        # Include noncontiguous low sets, q < m, no lows, all lows, tied maxima.
        groups = [(q, 3, n, [0, 2] if n else []) for q in (2, 3) for n in range(q+1)]
        rows = propose(toy(), groups)
        self.assertEqual([tuple(r[:4]) for r in rows], groups)
        self.assertEqual(json.loads(json.dumps(rows)), rows)
        for q, m, n, S, branches in rows:
            expected = Counter()
            for x in product(S+[m], repeat=3):
                if x.count(m) != 3-n:
                    continue
                top = max(x[0]+1, x[1], x[2], q-1) * (q-1)
                expected[top*ONE] += 1
            self.assertEqual([(M, count) for M, count, _ in branches], sorted(expected.items()))
            for _, _, lower in branches:
                self.assertEqual(len(lower), 3)
                self.assertTrue(lower[0] > lower[1] > lower[2] > 0)
                # The true D is at most four and the weakest rival is m-1.
                self.assertLess(lower[-1], 4*(q-1)*TICKS)

    def test_do_not_offer_on_tied_or_wrong_output(self):
        self.assertEqual(propose(toy(), [(0, 3, 1, [2]), (1, 3, 0, [])]), [])

    def test_invalid_candidate_domains(self):
        for group in [(3, 2, 0, []), (2, 3, 3, [1]), (2, 3, 1, [0, 0]),
                      (2, 3, 1, []), (3, 3, 0, [2]), (3, 3, 2, [3])]:
            with self.subTest(group=group), self.assertRaises(ValueError):
                propose(toy(), [group])
        with self.assertRaises(ValueError):
            propose(toy(), [(3, 3, 2, [0]), (3, 3, 2, [1])])


if __name__ == "__main__":
    unittest.main()
