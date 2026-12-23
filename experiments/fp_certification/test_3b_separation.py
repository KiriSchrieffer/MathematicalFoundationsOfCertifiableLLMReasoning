"""Exact regressions for the two-input separation family in Phase 3B."""
import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from . import preflight as p
else:
    import preflight as p


U = Fraction(1, 2**24)
ETA = Fraction(1, 2**150)
A = 1 + U


def recurrence(x, tight):
    """Propagate the constant and the coefficient of lambda_1 * v."""
    def dot_bounds(n):
        if tight:
            return A**n - 1, n * A**(n - 1) * ETA
        return A**(2*n) - 1, 2*n * A**(2*n) * ETA

    g2, t2 = dot_bounds(2)
    g1, t1 = dot_bounds(1)
    c, e = (1 + g2) * ETA * x + t2, U + g2 * A  # Value aggregation
    c, e = c + g1*c + t1, e + g1*(1 + e)       # Output projection
    c, e = A*c + (0 if tight else ETA), A*e + U  # Residual addition
    return c + g1*c + 2*t1, e + g1*(1 + e)     # Two rounded logits


class SeparationTests(unittest.TestCase):
    def test_both_inputs_strictly_correct(self):
        for b in range(29):
            x = 2**b
            w = dict(E=[[p.ONE], [x*p.ONE], [0]], P=[[0], [0]],
                     Q=[[0]], K=[[0]], V=[[p.ONE]], O=[[p.ONE]], U=[[0, 0, p.ONE]])
            for t, v in enumerate((1, x)):
                with self.subTest(b=b, token=t):
                    self.assertEqual(p.forward(w, [t, 2]), [0, 0, v*p.ONE//2])
                    self.assertEqual(p.real_margin(w, [t, 2]), [v*10**12//2]*2)

    def check_family(self, tight, threshold):
        for b in range(29):
            with self.subTest(b=b):
                x = 2**b
                c, e = recurrence(x, tight)
                if tight:
                    self.assertEqual((c, e), (ETA*(A**5*x + 2*A**4 + A**2 + 2), A**6 - 1))
                else:
                    self.assertEqual((c, e), (ETA*(A**9*(x + 4) + 2*A**5 + 5*A**2), A**10 - 1))

                # h_1=h_2=1. Check all corners of the two denominator intervals.
                pairs = [(v, (d1 + d2)*c + v*e)
                         for v, d1, d2 in product((1, x), (1-U, A), (1-U, A))]
                separate = min(g for g, _ in pairs) - max(loss for _, loss in pairs)
                joint = min(g - loss for g, loss in pairs)
                self.assertEqual(separate, 1 - x*e - 2*A*c)
                self.assertEqual(joint, 1 - e - 2*A*c)
                self.assertEqual(joint - separate, (x - 1)*e)
                self.assertGreater(joint, Fraction(99, 100))
                self.assertGreater(separate if b < threshold else -separate, 0)

    def test_conservative_threshold(self):
        self.check_family(tight=False, threshold=21)

    def test_tight_threshold(self):
        self.check_family(tight=True, threshold=22)


if __name__ == "__main__":
    unittest.main()
