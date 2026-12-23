"""Synthetic full-domain checks of the diagnostic controls only."""
from itertools import product
from fractions import Fraction as F
import unittest

from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d2.test_half import trace,all_cells
from experiments.fp_certification.phase3e2.numerics import controls,dual,numeric,verify,prefix,signed


class ControlCases(unittest.TestCase):
    def test_tiny_all(self):
        for v,k,d in ((2,2,1),(3,2,3),(3,3,2)):
            w=synthetic(v,k,d,0)[0]
            ordinary=numeric.Numeric(w)
            saved=(prefix.half,signed.half,signed._add_error,signed._conditional)
            counter=controls.Controls(w,bound=ordinary.base)
            for axes in all_cells(ordinary.base):
                data=counter.evaluate(axes)
                reference=ordinary.prove(axes)
                self.assertTrue(verify.Checker(w).verify(axes,None,reference))
                for x in product(*axes):
                    _,_,D,*_,y=trace(w,x)
                    for row,original in zip(data,reference,strict=True):
                        gap=y[max(x)]-y[row["rival"]]
                        self.assertEqual(row["scores"]["N"],original["weighted"])
                        self.assertLessEqual(max(row["scores"].values())*controls.I**2,gap*D<<40)
            self.assertEqual(saved,(prefix.half,signed.half,signed._add_error,signed._conditional))

    def test_nontrivial_multiplier(self):
        rows=[[(4,0,0)],[(1,2,-3),(3,-5,0)]]
        unit=1<<24
        val=dual.solve(rows,3,5,7,[(unit-1,unit+1)]*2,unit)
        self.assertEqual(val.value,F(2*unit-7,2*unit-1))
        self.assertEqual(val.multiplier,F(unit,2*unit-1))
        self.assertLess(val.value,2)
        self.assertEqual(controls._compare(rows,3,5,7,val),(0,0,True))

    def test_joint_activation(self):
        n=1<<24
        axes=[[(n,-2,2*n),(n,1,-n)],[(1,0,0)]]
        dl=dh=n+1
        sol=dual.solve(axes,1,dl,dh,[(n-1,n+1)]*2,n)
        obs=verify._dual(axes,1,dl,dh,[sol.multiplier.numerator,sol.multiplier.denominator])
        self.assertEqual(sol.value,obs)


if __name__=="__main__":
    unittest.main()
