"""Regression and consistency tests. These tests do not prove the general bound."""
import contextlib
import io
import json
import math
import random
import struct
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

import preflight as p


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def host_forward(w, tokens):
    """Cross-check only. The host exp and double operations are not the spec."""
    def add(x, y):
        return [f32(a + b) for a, b in zip(x, y, strict=True)]

    def dot(x, y):
        s = 0.
        for a, b in zip(x, y, strict=True):
            s = f32(s + f32(a * b))
        return s

    def linear(x, mat):
        return [dot(x, col) for col in zip(*mat, strict=True)]

    w = {key: [[a / p.ONE for a in row] for row in mat] for key, mat in w.items()}
    rows = [add(w["E"][t], w["P"][i]) for i, t in enumerate(tokens)]
    q = linear(rows[-1], w["Q"])
    s = [f32(dot(q, linear(r, w["K"])) / f32(math.sqrt(len(q)))) for r in rows]
    h = [f32(math.exp(f32(a - max(s)))) for a in s]
    den = dot(h, [1.] * len(h))
    z = linear([f32(a / den) for a in h], [linear(r, w["V"]) for r in rows])
    return linear(add(rows[-1], linear(z, w["O"])), w["U"])


class PreflightTests(unittest.TestCase):
    def test_real_margins_against_direct_decimal_forward(self):
        # Independent operation order and Decimal functions, numerical diagnostic only.
        def dot(x, y):
            return sum(a * b for a, b in zip(x, y, strict=True))

        def linear(x, mat):
            return [dot(x, col) for col in zip(*mat, strict=True)]

        def add(x, y):
            return [a + b for a, b in zip(x, y, strict=True)]

        saved = json.loads((p.ROOT / "preflight.json").read_text("utf-8"))
        with localcontext() as ctx:
            ctx.prec = 85
            for example in saved["reference_probes"]:
                seed, x = example["seed"], example["tokens"]
                with np.load(p.OLD / f"models/4-64-{seed}.npz", allow_pickle=False) as file:
                    w = {k: [[Decimal.from_float(float(t)) for t in row] for row in file[k]]
                         for k in "EPQKVOU"}
                rows = [add(w["E"][t], w["P"][i]) for i, t in enumerate(x)]
                q = linear(rows[-1], w["Q"])
                scores = [dot(q, linear(r, w["K"])) / Decimal(len(q)).sqrt() for r in rows]
                h = [s.exp() for s in scores]
                z = linear([a / sum(h) for a in h], [linear(r, w["V"]) for r in rows])
                y = linear(add(rows[-1], linear(z, w["O"])), w["U"])
                target_logit = y.pop(max(x))
                margin = (target_logit - max(y)) * 10**12
                lo, hi = example["real_margin_interval_in_1e_minus_12"]
                self.assertLessEqual(lo, margin)
                self.assertLessEqual(margin, hi)

    def test_grid_boundaries(self):
        self.assertEqual(p.rn(1, 2), 0)
        self.assertEqual(p.rn(-3, 2), -2)
        self.assertEqual(p.rn(2**24 - 1, 2), 2**23)
        self.assertEqual(p.rn(p.ONE + 2**125), p.ONE)
        self.assertEqual(p.rn(p.ONE + 3 * 2**125), p.ONE + 2**127)
        self.assertEqual(p.rn(p.MAX), p.MAX)
        with self.assertRaises(OverflowError):
            p.rn(p.MAX + 2**252)

    def test_multiply_then_add(self):
        # The rounded product of (1+2^-23)(1-2^-23) is exactly 1.
        self.assertEqual(p.dot([-p.ONE, p.ONE + 2**126], [p.ONE, p.ONE - 2**126]), 0)
        self.assertEqual(p.total([p.ONE, 2**125, -p.ONE]), 0)
        self.assertEqual(p.total([p.ONE, -p.ONE, 2**125]), 2**125)

    def test_grid_random(self):
        rng = random.Random(912)
        for _ in range(500):
            x = math.ldexp(rng.uniform(-1, 1), rng.randint(-155, 125))
            a, b = x.as_integer_ratio()
            self.assertEqual(p.rn(a * p.ONE, b), int(f32(x) * p.ONE))

    def test_scalar_functions(self):
        for d in (1, 2, 3, 8, 16, 32, 128):
            self.assertEqual(p.sqrt_int(d), int(f32(math.sqrt(d)) * p.ONE))
        for z in (0, -1, -2, -35, -88, -100, -103, -104, -150, -200):
            self.assertEqual(p.exp_negative(z * p.ONE), int(f32(math.exp(z)) * p.ONE))
        with self.assertRaises(ValueError):
            p.exp_negative(1)

    def test_reference_matches_separate_host_path_on_four_examples(self):
        saved = json.loads((p.ROOT / "preflight.json").read_text("utf-8"))
        for example in saved["reference_probes"]:
            seed, x = example["seed"], example["tokens"]
            w = p.read_weights(seed, p.read_base(seed))
            host = host_forward(w, x)
            self.assertEqual(p.forward(w, x), [int(a * p.ONE) for a in host])

    def test_scalar_real_enclosure_and_tie(self):
        w = {key: [[p.ONE]] for key in ("Q", "K", "V", "O")}
        w.update(E=[[p.ONE], [0]], P=[[0], [0]], U=[[0, p.ONE]])
        # x=(0,1) has a zero query, so the exact weight of each item is 1/2.
        self.assertEqual(p.real_margin(w, [0, 1]), [5 * 10**11] * 2)
        self.assertEqual(p.real_margin(w, [1, 1]), [0, 0])
        self.assertEqual(p.forward(w, [1, 1]), [0, 0])

    def test_strict_separation_with_prescribed_envelope(self):
        # THEORY section 5. Both rival columns are zero; |Delta U|=1.
        u, eta = Fraction(1, 2**24), Fraction(1, 2**150)
        A = 1 + u
        gamma = lambda n: A ** (2 * n) - 1
        tau = lambda n: 2 * n * A ** (2 * n) * eta
        # S = lambda_1 * v, R = C + lambda_1 * E * v.
        C = (1 + gamma(2)) * eta * 2**24 + tau(2)
        E = u + gamma(2) * A
        C, E = C * (1 + gamma(1)) + tau(1), E + gamma(1) * (1 + E)
        C, E = C * A + eta, E * A + u
        C, E = C * (1 + gamma(1)) + 2 * tau(1), E + gamma(1) * (1 + E)
        # h_i = 1, p_i = 1 for both denominator depths. Worst D bound = 2A.
        values = [1, 2**24]
        losses = [2 * A * C + v * E for v in values]
        separate = min(values) - max(losses)
        joint = min(v - e for v, e in zip(values, losses, strict=True))
        self.assertLess(separate, 0)
        self.assertGreater(joint, Fraction(99, 100))
        w = dict(E=[[p.ONE], [2**24 * p.ONE], [0]], P=[[0], [0]], Q=[[0]], K=[[0]],
                 V=[[p.ONE]], O=[[p.ONE]], U=[[0, 0, p.ONE]])
        for t, v in enumerate(values):
            self.assertEqual(p.forward(w, [t, 2]), [0, 0, v * p.ONE // 2])

    def test_archived_planning_probes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            p.main()
        self.assertEqual(json.loads(buf.getvalue()), json.loads((p.ROOT / "preflight.json").read_text("utf-8")))


if __name__ == "__main__":
    unittest.main()
