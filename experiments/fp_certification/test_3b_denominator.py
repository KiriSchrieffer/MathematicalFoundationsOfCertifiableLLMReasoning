"""Exact small checks for the binary32 denominator and its two relaxations."""
import unittest
from fractions import Fraction
from itertools import product
from math import prod

if __package__:
    from . import preflight as p
else:
    import preflight as p


ONE = p.ONE  # one in units of 2**-149
U = Fraction(1, 2**24)
CHI = U / (1 + U)


def chain_sum(h, factors):
    """Real recurrence with one factor per addition after the exact first step."""
    d = h[0]
    for a, r in zip(h[1:], factors, strict=True):
        d = (d + a) * r
    return d


class DenominatorTests(unittest.TestCase):
    def test_exact_decomposition(self):
        grid = (0, 1, 2**23 - 1, 2**23, ONE >> 24, 3 * (ONE >> 24), ONE >> 2, ONE)
        for h in product(grid, repeat=4):
            if ONE not in h:
                continue
            d, factors = h[0], []
            for a in h[1:]:
                exact = d + a
                d = p.rn(exact)
                r = Fraction(d, exact) if exact else Fraction(1)
                self.assertLessEqual(abs(r - 1), CHI)
                factors.append(r)
            # With zero-based indexing, the first two values share all factors.
            delta = [prod(factors[max(0, i - 1):]) for i in range(len(h))]
            self.assertEqual(sum(a * w for a, w in zip(h, delta, strict=True)), p.total(h))
            self.assertEqual(d, chain_sum(h, factors))
            self.assertGreaterEqual(d, ONE)

    def test_subnormal_exact_addition_and_midpoints(self):
        self.assertEqual(p.total([1, 2**23 - 2]), 2**23 - 1)
        self.assertEqual(p.total([2**23 - 1, 1]), 2**23)
        self.assertEqual(p.rn(1, 2), 0)  # division lacks the pure relative bound
        half = ONE >> 24
        self.assertEqual(p.total([ONE, half]), ONE)
        self.assertEqual(p.total([ONE, 3 * half]), ONE + 4 * half)
        self.assertEqual(Fraction(half, ONE + half), CHI)

    def test_saturation(self):
        cap = (2**24) * ONE
        self.assertEqual(p.total([cap - ONE, ONE]), cap)
        for inc in (0, 1, ONE // 2, ONE - (ONE >> 24), ONE):
            self.assertEqual(p.rn(cap + inc), cap)
        self.assertEqual(p.rn(cap + ONE + (ONE >> 23)), cap + 2 * ONE)

    def test_denominator_is_not_exact_real_sum(self):
        h = (ONE, p.exp_negative(-20 * ONE))
        self.assertTrue(0 < h[1] <= ONE >> 26)
        self.assertEqual(p.total(h), ONE)
        self.assertGreater(Fraction(sum(h), p.total(h)), 1)
        h = (ONE, p.exp_negative(-150 * ONE))
        self.assertEqual(h, (ONE, 0))
        self.assertEqual(p.total(h), ONE)
        self.assertLess(chain_sum(h, [1 - U]), p.total(h))

    def test_chain_box_and_thresholds(self):
        alpha = Fraction(1, 3)
        for h in [(1, 0), (0, 1, U), (U, 1, 1, 0, Fraction(1, 4))]:
            k = len(h)
            beta = [Fraction((-1)**i, i + 1) for i in range(k)]
            offset = sum(a * b for a, b in zip(h, beta, strict=True))
            ends = (1 - U, 1 + U)
            chain = [chain_sum(h, f) for f in product(ends, repeat=k - 1)]
            depths = [k - max(i, 2) + 1 for i in range(1, k + 1)]
            box = [sum(a * r**n for a, r, n in zip(h, f, depths, strict=True))
                   for f in product(ends, repeat=k)]
            worst = min(alpha + offset / d for d in box)
            for t in (alpha - 1, alpha, alpha + 1, worst - U, worst, worst + U):
                c = alpha - t
                endpoint = ends[0] if c >= 0 else ends[1]
                bound = offset + c * sum(a * endpoint**n for a, n in zip(h, depths, strict=True))
                self.assertEqual(bound, min(offset + c * d for d in chain))
                self.assertEqual(bound, min(offset + c * d for d in box))
                self.assertEqual(bound > 0, worst > t)
                self.assertEqual(bound == 0, worst == t)

    def test_wrong_endpoint_would_accept_a_tie(self):
        # h=(1,0), alpha=-1 and offset=1. The actual weighted margin is zero.
        self.assertEqual(1 - Fraction(p.total([ONE, 0]), ONE), 0)
        self.assertGreater(1 - (1 - U), 0)
        self.assertLess(1 - (1 + U), 0)


if __name__ == "__main__":
    unittest.main()
