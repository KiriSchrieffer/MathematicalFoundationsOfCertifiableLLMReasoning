"""Counterchecks of the signed-gain identity and cutoff implications."""
from itertools import product
from unittest import TestCase
from random import Random
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d2.test_half import all_cells,trace
from experiments.fp_certification.phase3e2.numerics.gaps import Gaps, TICK, PROJECTION
from experiments.fp_certification.phase3e2.numerics.numeric import Numeric


class DecompositionTests(TestCase):
    def test_single_term_identity(self):
        rng=Random(80907)
        for _ in range(5000):
            a,b=[rng.randrange(-100,100) for i in (0,1)]
            C,E,h,L=[rng.randrange(100) for i in range(4)]
            U=L+rng.randrange(100)
            joint=min(h*(d*(a-C)+b-E) for d in (L,U))
            sep=min(h*(d*a+b) for d in (L,U))-max(h*(d*C+E) for d in (L,U))
            self.assertEqual(joint-sep,h*(U-L)*min(C,max(0,a)))

    def test_full_corner_and_actual_d(self):
        for v,k,d in ((3,3,2),(4,4,4)):
            w=synthetic(v,k,d,3)[0]
            ctx=Gaps(w)
            for axes in all_cells(Numeric(w).base):
                expected=ctx.exact(axes,True)
                tests=[[] for e in expected]
                for x in product(*axes):
                    q,m=x[-1],max(x)
                    _,h,D,*_=trace(w,x)
                    for j,(a,C,_) in enumerate(ctx.direct(q,m)):
                        B=sum(val*ctx.slot(i,x[i],m)[j][0] for i,val in enumerate(h))
                        E=sum(val*ctx.slot(i,x[i],m)[j][1] for i,val in enumerate(h))
                        terms=[]
                        for corners in product(*ctx.k.ends):
                            den=sum(t*c for t,c in zip(h,corners,strict=True))
                            terms.append((B+a*den,E+C*den))
                        g=min(b for b,e in terms)
                        e=max(e for b,e in terms)
                        tests[j].append((g,e,g-e,min(b-t for b,t in terms),
                                         B-E+(a-C)*(D<<ctx.k.shift)))
                for check,rows in zip(expected,tests,strict=True):
                    s,e,t,f,dval=zip(*rows,strict=True)
                    self.assertEqual(check["F3"],min(s)-max(e))
                    self.assertEqual(check["shared"],min(t))
                    self.assertEqual(check["F4"],min(f))
                    self.assertEqual(check["actual"],min(dval))
                    self.assertTrue(max(e)*TICK<=ctx.loss*ctx.unit)
                    self.assertTrue((min(dval)-min(f))*TICK<=ctx.change*ctx.unit)

    def test_denominator_only_changes_sign(self):
        # h=(1,0), D=1, alpha=1. Offset cancels 1-u/2. No network claim.
        I=ref.ONE
        u=I>>24
        self.assertEqual(ref.total([I,0]),I)
        self.assertLess((I-u)-(I-u//2),0)
        self.assertGreater(I-(I-u//2),0)


if __name__=="__main__":
    unittest.main()
