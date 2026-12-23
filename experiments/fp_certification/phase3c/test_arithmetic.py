"""Reproducible edge cases and independent diagnostics of the arithmetic core."""
import json
import random
import unittest
from decimal import Decimal, localcontext
from unittest.mock import patch

from experiments.fp_certification import preflight as ref
from . import arithmetic as a

U = a.ONE


def tiny():
    return dict(E=[[U], [-U]], P=[[0], [0]], Q=[[U]], K=[[0]],
                V=[[U]], O=[[U]], U=[[0, U]])


class ArithmeticTests(unittest.TestCase):
    def test_adjacent_values_and_upward_rounding(self):
        # Subnormals, the smallest normal, every regular binade and its upper endpoint.
        pairs = [(0, 1), (1, 1), (2**23 - 1, 1)]
        for step in range(254):
            for left in (2**23, 2**23 + 1, 2**24 - 1):
                if (left << step) < a.MAX:
                    pairs.append((left << step, 1 << step))
        for x, delta in pairs:
            near = x + delta if x // delta & 1 else x
            for i, want in enumerate((x, x, near, x + delta, x + delta)):
                exact = 4*x + i*delta
                self.assertEqual(a.rn(exact, 4), want)
                self.assertEqual(a.rn(-exact, 4), -want)
                self.assertEqual(a.up(exact, 4), x + delta if i else x)
                self.assertEqual(a._dyadic(exact, 2), want)

    def test_invalid_and_exact_range_precondition(self):
        for args in ((1, 0), (1, -1), (True,), (0.0,), (a.MAX*3 + 1, 3), (-a.MAX - 1,)):
            with self.assertRaises(ArithmeticError):
                a.rn(*args)
        for fn, args in ((a.up, (-1,)), (a.sqrt_int, (0,)), (a.sqrt_int, (1 << 256,)),
                         (a.exp_neg, (1,)), (a.exp_neg, (-a.MAX-1,)),
                         (a.dot, ([a.MAX, a.MAX], [2*U, -2*U])),
                         (a.dot, ([a.MAX, 1, -1], [U, U, U]))):
            with self.assertRaises(ArithmeticError):
                fn(*args)
        for x in ([-1, 0], [True, 0], [1, 2], [1]):
            with self.assertRaises(ValueError):
                a.forward(tiny(), x)

    def test_sqrt_midpoints(self):
        for k in (1, 2, 3, 8, 32, 128, 10**6, 10**30):
            self.assertEqual(a.sqrt_int(k), ref.sqrt_int(k))
        for k in (2**24 + 1, 2**24 + 3):
            self.assertEqual(a.sqrt_int(k*k), (k + 1 if k % 4 == 3 else k - 1)*U)
            self.assertEqual(a.sqrt_int(k*k - 1), (k-1)*U)
            self.assertEqual(a.sqrt_int(k*k + 1), (k+1)*U)

    def test_exp_interval_and_independent_rounding(self):
        rng = random.Random(392)
        cases = [0, 1, 2**23, U, 88*U, 103*U, 104*U, 150*U-1, 150*U]
        cases.extend(a.rn(rng.randrange(150*U)) for _ in range(96))
        with localcontext() as ctx:
            ctx.prec = 160
            for mag in cases:
                approx = (-Decimal(mag) / U).exp()
                lo, hi = a._exp_bounds(mag, 192, 20)
                self.assertLessEqual(lo, approx * (1 << 192))
                self.assertLessEqual(approx * (1 << 192), hi)
                self.assertEqual(a.exp_neg(-mag), ref.exp_negative(-mag))
        self.assertEqual(a.exp_neg(-a.MAX), 0)

    def test_unresolved_is_not_a_value(self):
        a.exp_neg.cache_clear()
        with patch.object(a, "_exp_bounds", side_effect=lambda x, bits, n: (0, 1 << bits)):
            with self.assertRaises(a.Unresolved):
                a.exp_neg(-U)
        self.assertEqual(a.exp_neg(-U), ref.exp_negative(-U))

    def test_nonfused_order_and_gradual_underflow(self):
        self.assertEqual(a.dot([U, U >> 24, -U], [U]*3), 0)
        self.assertEqual(a.dot([U, -U, U >> 24], [U]*3), U >> 24)
        self.assertEqual(a.dot([-U, U + (U >> 23)], [U, U - (U >> 23)]), 0)
        self.assertEqual(a.dot([1, 3], [U//2, U//2]), 2)
        self.assertEqual(a.add([2**23, -2**23], [1-2**23, 2**23-1]), [1, -1])

    def test_range_pass_and_conservative_failure(self):
        r, s, v = a.front(tiny())
        self.assertEqual(r, [[U], [-U]])
        self.assertEqual(s, [[[0, 0], [0, 0]]]*2)
        self.assertEqual(v, [r, r])
        self.assertEqual(a.forward(tiny(), [0, 1]), [0, -U])
        w = tiny()
        w["V"], w["O"] = [[a.MAX]], [[0]]
        self.assertEqual(a.forward(w, [0, 1]), [0, -U])
        with self.assertRaises(OverflowError):
            a.front(w)
        for weight, value, x in (("K", [[a.MAX]], [0, 1]), ("U", [[0, a.MAX]], [0, 0])):
            w = tiny()
            w[weight] = value
            with self.assertRaises(OverflowError):
                a.front(w)
            with self.assertRaises(OverflowError):
                a.forward(w, x)

    def test_real_probe_logits(self):
        saved = json.loads((ref.ROOT / "preflight.json").read_text("utf-8"))
        for example in saved["reference_probes"]:
            seed, x = example["seed"], example["tokens"]
            w = ref.read_weights(seed, ref.read_base(seed))
            self.assertEqual(a.forward(w, x), ref.forward(w, x))


if __name__ == "__main__":
    unittest.main()
