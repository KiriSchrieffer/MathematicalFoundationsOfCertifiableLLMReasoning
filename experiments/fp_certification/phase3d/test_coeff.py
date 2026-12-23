"""Check directed integer tables against the original Phase 3C proof kernel."""
from fractions import Fraction as F
from math import ceil, floor
import unittest

import numpy as np

from experiments.fp_certification.phase3c.checker import Kernel, ONE, dot
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d.coeff import _ticks, coefficients


def recover(kernel, q, m, j, i, t):
    """Undo the 3C endpoint multiplication to recover unrounded a,b,C,E."""
    slot = j - int(j > m)
    diff = [row[m]-row[j] for row in zip(*kernel.columns, strict=True)]
    a = F(dot(kernel.r[q], diff), ONE**2)
    b = F(dot(kernel.vo[i][t], diff), ONE**3)
    L = kernel.coeff[0]*ONE**2
    scaled = kernel.alpha(q, m)[i][slot]
    endpoint = kernel.ends[i][int(scaled < 0)]
    alpha = F(scaled, L*endpoint)
    beta = F(kernel.beta(m, i, t)[slot], L << kernel.shift)
    return a, b, a-alpha, b-beta


class CoefficientTests(unittest.TestCase):
    def check_alignment(self, w, bits):
        model = Kernel(w)
        k, d, v = model.k, model.d, model.v
        result = coefficients(w, bits)
        self.assertEqual(model.scores, result["scores"])
        for name, shape in (("a", (v,v,v)), ("C", (v,v,v)),
                            ("b", (v,k,v,v)), ("E", (v,k,v,v)),
                            ("acol", (v,v)), ("Ccol", (v,v)),
                            ("bcol", (k,v,v)), ("Ecol", (k,v,v))):
            x = result[name]
            self.assertEqual(x.shape, shape)
            self.assertEqual(x.dtype, np.int64)
            self.assertTrue(x.flags.c_contiguous)
        Q = 1 << bits
        tau = d * (1+F(1, 2**24))**(d-1) * F(1, 2**150)
        for m in range(v):
            # A zero rival reduces the pair loss to the single-column loss
            # plus one extra last-dot absolute rounding allowance.
            rival = (m+1) % v
            other = dict(w)
            other["U"] = [[0 if j == rival else x for j, x in enumerate(row)] for row in w["U"]]
            zero = Kernel(other)
            for i in range(k):
                for t in range(v):
                    for q in range(v):
                        a, b, C, E = recover(zero,q,m,rival,i,t)
                        self.assertEqual(result["acol"][q,m], floor(a*Q))
                        self.assertEqual(result["bcol"][i,t,m], floor(b*Q))
                        self.assertEqual(result["Ccol"][q,m], ceil((C-tau)*Q))
                        self.assertEqual(result["Ecol"][i,t,m], ceil(E*Q))
                        for j in range(v):
                            a, b, C, E = (0,0,0,0) if m == j else recover(model,q,m,j,i,t)
                            self.assertEqual(result["a"][q,m,j], floor(a*Q))
                            self.assertEqual(result["b"][m,i,t,j], floor(b*Q))
                            self.assertEqual(result["C"][q,m,j], ceil(C*Q))
                            self.assertEqual(result["E"][m,i,t,j], ceil(E*Q))

    def test_signed_and_subnormal(self):
        w, _ = synthetic(4,3,4,7)
        w["U"][0][0] = -1
        w["O"][1][0] = 1
        self.check_alignment(w,44)

    def test_single_coordinate(self):
        self.check_alignment(synthetic(3,2,1,5)[0],5)

    def test_rounding_direction_and_overflow(self):
        arr = np.array([-5,-4,-3,0,2,3,4,5], dtype=object)
        self.assertEqual(_ticks(arr,2).tolist(), [-2,-1,-1,0,0,0,1,1])
        self.assertEqual(_ticks(arr,2,True).tolist(), [-1,-1,0,0,1,1,1,2])
        with self.assertRaises(OverflowError):
            _ticks(np.array([1<<127], dtype=object), 64)
        with self.assertRaises(ValueError):
            coefficients({}, True)


if __name__ == "__main__":
    unittest.main()
