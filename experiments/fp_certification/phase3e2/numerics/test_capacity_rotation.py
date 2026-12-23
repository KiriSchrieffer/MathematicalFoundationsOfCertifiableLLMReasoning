"""Verify C*(B) for a function-preserving rotation at an explicit proof language."""
import unittest
from itertools import product
from fractions import Fraction as F

from experiments.fp_certification.phase3e2.numerics.test_rotation import model
from experiments.fp_certification.phase3e2.numerics.gaps import Gaps
from experiments.fp_certification.phase3d2.half import Bound


class CapacityTests(unittest.TestCase):
    def test_exact_capacity_curve(self):
        for rotate in (False,True):
            w=model(rotate)
            g=Gaps(w)
            h=Bound(w)
            scores=[]
            for axis in ([0,1],[0],[1]):
                cells=[axis,[2]]
                d=g.exact(cells,True)
                sig=[min((r[k]<<40)//g.unit for r in d)>0 for k in ("F3","F4","actual")]
                sig.append(min(r["weighted"] for r in h.prove(cells))>0)
                scores.append(sig)
            expect=[(0,1),(1,1),(1,1),(1,1)] if not rotate else [
                    (0,F(1,2)),(0,F(1,2)),(0,F(1,2)),(1,1)]
            for z,(root,l,r) in enumerate(zip(*scores)):
                self.assertEqual((root,max(root,F(l+r,2))),expect[z])

    def test_precision_family(self):
        for p in (16,17,20,24,32,53,80,110):
            u=F(1,1<<p)
            A=1+u
            K=A**12-1
            for f in (1,F(1,2),0):
                eps=40*u**2*f
                T=5-2*A*(A**5*(F(5,2)-48*u)+eps)
                self.assertLess(T-6*K,-5*u)
                self.assertGreater(T-5*K,5*u)
                self.assertLess(T-8*K,-29*u)

    def test_geometric_extremes(self):
        # In dimension 2 a 3-4-5 rotation gives exact Cauchy saturation.
        T=((F(3,5),F(4,5)),(F(4,5),F(-3,5)))
        def dot(x,y):
            return sum(a*b for a,b in zip(x,y))
        def change(v):
            return [dot(r,v) for r in T]
        def mass(v,w):
            return sum(abs(a*b) for a,b in zip(v,w))
        v,w=[25,0],[-7,24]
        self.assertEqual(dot(v,w),dot(change(v),change(w)))
        self.assertEqual(mass(v,w),abs(dot(v,w)))
        self.assertEqual(mass(change(v),change(w))**2,dot(v,v)*dot(w,w))


if __name__=="__main__":
    unittest.main()
