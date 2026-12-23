"""Independent numerical and combinatorial cross-checks of the R benchmark."""
from decimal import Decimal, localcontext
from itertools import product
from math import comb
import unittest

from experiments.fp_certification.phase3c.checker import load_official
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d import real, real_dp, real_refine


def direct_enclosure(tab, x, j):
    h, _, z, _ = tab
    m, q = max(x), x[-1]
    lo = hi = 0
    for i, t in enumerate(x):
        row = z[q][i][t]
        delta = row[m]-row[j]
        a, b = h[q][i][t]
        lo += min(a*delta, b*delta)
        hi += max(a*delta, b*delta)
    return lo, hi


class RealTests(unittest.TestCase):
    def test_official_decimal_projections(self):
        # This independent Decimal path is a diagnostic, not the trusted exp bound.
        def dot(x, y):
            return sum(a*b for a, b in zip(x, y, strict=True))

        def mv(x, matrix):
            return [dot(x, col) for col in zip(*matrix, strict=True)]

        def add(x, y):
            return [a+b for a, b in zip(x, y, strict=True)]

        with localcontext() as context:
            context.prec = 190
            for seed in (123, 17194, 1951):
                weights = load_official(seed)
                h, shift, logits, log_shift = real.tables(weights)
                w = {k: [[Decimal(t)/(1<<149) for t in row] for row in mat]
                     for k, mat in weights.items()}
                rows = [[add(e, pos) for e in w["E"]] for pos in w["P"]]
                keys = [[mv(r, w["K"]) for r in layer] for layer in rows]
                paths = [[mv(mv(r, w["V"]), w["O"]) for r in layer] for layer in rows]
                root = Decimal(len(w["Q"])).sqrt()
                for q, r in enumerate(rows[-1]):
                    query = mv(r, w["Q"])
                    scores = [[dot(query, key)/root for key in layer] for layer in keys]
                    peak = max(map(max, scores))
                    for i, layer in enumerate(scores):
                        for t, score in enumerate(layer):
                            lo, hi = h[q][i][t]
                            value = (score-peak).exp()*(1<<shift)
                            self.assertLessEqual(lo, value)
                            self.assertLessEqual(value, hi)
                            self.assertLessEqual(hi-lo, 1)
                            self.assertGreater(lo, 0)
                        # Spot-check the path in non-distributed order.
                        t = (17*q+13*i)%len(rows[-1])
                        expected = mv(add(r, paths[i][t]), w["U"])
                        self.assertEqual([v*(1<<log_shift) for v in expected], logits[q][i][t])
                del h, logits

    def test_signed_interval_dp_and_witness_by_enumeration(self):
        # Test both the Cartesian group and "at least one outside" membership,
        # including q<m, n=0, holes in S and positive/negative costs.
        k = v = 4
        table = real.tables(synthetic(v, k, 2, 0)[0])
        statuses = set()
        for q in range(v):
            for m in range(q, v):
                for n in range(k - int(q < m)):
                    for outside in (0, 1):
                        S = list(range(0, m, 2)) if n else []
                        group = (q, m, n, S, outside)
                        size = comb(k-1, n)*((m**n-len(S)**n) if outside else len(S)**n)
                        if not size:
                            continue
                        inputs = []
                        for prefix in product(range(m+1), repeat=k-1):
                            low = [t for t in prefix if t < m]
                            if len(low) == n and any(t not in S for t in low) == bool(outside):
                                inputs.append(prefix+(q,))
                        self.assertEqual(len(inputs), size)
                        direct = [direct_enclosure(table, x, j) for x in inputs for j in range(v) if j != m]
                        lo, hi, witness = real_dp.bound(table, group)
                        self.assertEqual((lo, hi), tuple(map(min, zip(*direct))))
                        self.assertEqual(witness is not None, hi <= 0)
                        statuses.add(witness is None)
                        if witness is not None:
                            x, j = witness
                            self.assertIn(x, inputs)
                            self.assertNotEqual(j, m)
                            self.assertEqual(direct_enclosure(table, x, j)[1], hi)
        self.assertEqual(statuses, {False, True})

    def test_equal_scores_strict_tie_and_invalid_set(self):
        weights = synthetic(3, 2, 4, 3)[0]
        weights["U"] = [[0]*3 for _ in range(4)]
        weights["Q"] = [[0]*4 for _ in range(4)]
        table = real.tables(weights)
        h, b, _, _ = table
        self.assertTrue(all(pair == (1<<b, 1<<b) for query in h for layer in query for pair in layer))
        self.assertEqual(real_dp.bound(table, (2, 2, 1, [0, 1], 0))[:2], (0, 0))
        with self.assertRaises(ValueError):
            real_dp.bound(table, (1, 2, 1, [0, 1], 0))
        with self.assertRaises(ValueError):
            real_dp.bound(table, (2, 2, 1, [0, 0], 0))

    def test_tail_and_irrational_scale(self):
        for bits in (32, 128, 256, 512, 1024):
            n, scale = real._exp_table([[[0, 1, 3, 1 << 800]]], 3, 1, bits)
            self.assertEqual(n[0][0][-1], (0, 1))
            self.assertEqual(n[0][0][0], (1<<scale, 1<<scale))
            with localcontext() as ctx:
                ctx.prec = 1200
                for a, (lo, hi) in zip((1, 3), n[0][0][1:3], strict=True):
                    y = (-Decimal(a)/(2*Decimal(3).sqrt())).exp()*(1<<scale)
                    self.assertLessEqual(lo, y)
                    self.assertLessEqual(y, hi)

    def test_disjoint_refinement_against_individual_inputs(self):
        table = real.tables(synthetic(5, 4, 2, 2)[0])
        cells = {}
        for x in product(range(5), repeat=4):
            q, m = x[-1], max(x)
            allowed = tuple(range(0, m, 2))
            low = [a for a in x[:-1] if a<m]
            if low and all(a in allowed for a in low):
                continue
            pattern = sum(1 << i for i, t in enumerate(x[:-1]) if t<m)
            cell = (q, m, len(low), allowed if low else (), int(bool(low)), max(low, default=-1), pattern)
            cells.setdefault(cell, []).append(x)
        for (q,m,n,S,outside,cut,pattern), inputs in cells.items():
            row = q,m,n,list(S),outside,cut,pattern
            lo, hi, witness = real_refine.bound(table, row)
            direct = [direct_enclosure(table, x, j) for x in inputs for j in range(5) if j != m]
            self.assertEqual((lo,hi),tuple(map(min,zip(*direct))))
            if witness:
                x,j = witness
                self.assertIn(x, inputs)
                self.assertNotEqual(j, m)
                self.assertEqual(direct_enclosure(table, x, j)[1], hi)


if __name__ == "__main__":
    unittest.main()
