"""Directed cases complementing the fixed PCG64 grid in small.py."""
from collections import Counter
from itertools import product
import unittest

from experiments.fp_certification import preflight
from experiments.fp_certification.phase3c import small
from experiments.fp_certification.phase3c.checker import Kernel


class AuditTests(unittest.TestCase):
    def test_signed_integer_reference_roundtrip(self):
        w, raw = small.synthetic(3, 3, 1, 2)
        self.assertEqual(len(raw), 4*(3 + 3 + 4 + 3))
        self.assertEqual(small.synthetic(3, 3, 1, 2), (w, raw))
        result = small.exhaustive(w, Kernel(w))
        self.assertEqual(result["inputs"], 27)
        self.assertEqual(result["pointwise_bounds"], 54)

    def test_tie_excludes_every_group(self):
        w, _ = small.synthetic(3, 2, 1, 2)
        w["U"] = [[0, 0, 0]]
        stats = small.exhaustive(w, Kernel(w))
        self.assertEqual(stats["ties"], 9)
        self.assertEqual(stats["target_ties"], 9)
        self.assertEqual(stats["correct"], 1)
        self.assertEqual(stats["strict_correct"], 0)
        self.assertEqual(stats.get("accepted_inputs", 0), 0)

    def test_noncontiguous_set(self):
        w, _ = small.synthetic(4, 4, 1, 4)
        q, m, n, low = 1, 3, 2, [0, 2]
        branches = Kernel(w).evaluate(q, m, n, low)
        scores, _ = small.reference_tables(w)
        census = Counter()
        for prefix in product(low + [m], repeat=3):
            if sum(t < m for t in prefix) != n:
                continue
            x = prefix + (q,)
            s = [scores[q][i][t] for i, t in enumerate(x)]
            M = max(s)
            census[M] += 1
            den = preflight.total(preflight.exp_negative(preflight.rn(a-M)) for a in s)
            y = preflight.forward(w, x)
            for j, lower in enumerate(branches[M][1]):
                self.assertLessEqual(lower << (298-40), den*(y[m]-y[j]))
        self.assertEqual(sum(census.values()), 12)
        self.assertEqual(dict(census), {M: data[0] for M, data in branches.items()})

    def test_differential_oracle_detects_single_tick_error(self):
        class Mutant(Kernel):
            def evaluate(self, *args):
                groups = super().evaluate(*args)
                M = next(iter(groups))
                count, values = groups[M]
                groups[M] = count, (values[0] + 1, *values[1:])
                return groups

        w, _ = small.synthetic(3, 2, 1, 1)
        with self.assertRaisesRegex(ArithmeticError, "DP mismatch"):
            small.exhaustive(w, Mutant(w))


if __name__ == "__main__":
    unittest.main()
