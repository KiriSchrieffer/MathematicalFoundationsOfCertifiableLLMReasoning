"""Exact differential checks against the Phase 3A integer/Taylor reference."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
from functools import lru_cache
from unittest.mock import patch
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d2.test_half import all_cells,trace
from experiments.fp_certification.phase3e2.numerics.numeric import Numeric,I,J
from experiments.fp_certification.phase3e2.numerics import prefix


def _sum_products(row,col):
    out = [0]
    for a,b in zip(row,col,strict=True):
        out.append(ref.rn(out[-1] + ref.rn(a*b,I)))
    return out


def run_checks(case, w):
    verifier = Numeric(w)
    votes, comparisons, boxes = 0,0,0
    seen = set()
    for axes in all_cells(verifier.base):
        boxes+=1
        m=max(map(max,axes))
        result=verifier.prove(axes)
        info=verifier.base.envelope(axes)
        cols=verifier.base.U
        data=[prefix.column(info["y"],col) for col in cols]
        traces={j:prefix.compare(info["y"],cols[m],cols[j],data[m],data[j]) for j in range(len(cols)) if j!=m}
        endpoints={j:prefix.endpoint_gap(data[m],data[j]) for j in traces}
        case.assertEqual([r["rival"] for r in result],list(traces))
        for x in product(*axes):
            case.assertNotIn(x,seen)
            seen.add(x)
            _,_,D,_,_,_,y,logits=trace(w,x)
            paths=[_sum_products(y,col) for col in cols]
            case.assertEqual([p[-1] for p in paths],logits)
            for j,t in traces.items():
                for h,(cut,lattice) in enumerate(t["trace"],1):
                    case.assertLessEqual(cut,lattice)
                    case.assertLessEqual(lattice,(paths[m][h]-paths[j][h])*I)
                case.assertLessEqual(endpoints[j],(logits[m]-logits[j])*I)
                if len(cols[m])>1:
                    # The projected certificate has not evaluated the last add.
                    case.assertEqual(len(data[j].sums),len(cols[j]))
            for r in result:
                gap=logits[m]-logits[r["rival"]]
                comparisons+=1
                case.assertLessEqual(r["lower"]*I,gap<<40)
                case.assertLessEqual(r["weighted"]*J,gap*D<<40)
                for k in ("box","prefix","lattice"):
                    case.assertLessEqual(r[k]*I,gap<<40)
                if r["accepted"]:
                    case.assertGreater(gap,0)
                    votes+=1
    case.assertEqual(len(seen),len(cols)**len(w["P"]))
    return dict(inputs=len(seen),cells=boxes,rivals=comparisons,positive=votes)


class PrefixTests(unittest.TestCase):
    def test_cartesian(self):
        with patch.object(ref,"exp_negative",lru_cache(None)(ref.exp_negative)):
            for v,k,d in ((3,2,1),(3,3,4),(4,3,2),(4,4,4),(5,3,2)):
                for rep in range(3):
                    with self.subTest(grid=(v,k,d,rep)):
                        run_checks(self,synthetic(v,k,d,rep)[0])

    def test_grid_and_ties(self):
        for l,h in ((-I,0),(-2*I,-I),(-I,2*I),(I,2*I),(I//2,I)):
            for c1,c2 in ((I,I),(I,-I),(-I,I),(0,I),(3*I//8,3*I//8)):
                source=[(l,h),(l,h),(0,0)]
                a=[c1,c2,I]
                b=[c2,c1,0]
                t=prefix.column(source,a)
                s=prefix.column(source,b)
                r=prefix.compare(source,a,b,t,s)
                for x,y in product((l,h),repeat=2):
                    p=_sum_products([x,y,0],a)
                    q=_sum_products([x,y,0],b)
                    for i,(cut,grid) in enumerate(r["trace"],1):
                        self.assertLessEqual(cut,grid)
                        self.assertLessEqual(grid,(p[i]-q[i])*I)

    def test_subnormal(self):
        for cells in ([(-1,1),(1,3)],[(0,0),(2,2)],[(1,1),(-3,-3)]):
            for k in (0,I//2,I,3*I,-I):
                a=[k,-k]
                b=[-k, k]
                t=prefix.column(cells,a)
                s=prefix.column(cells,b)
                r=prefix.compare(cells,a,b,t,s)
                for row in product(*cells):
                    self.assertLessEqual(r["lattice"],(ref.dot(row,a)-ref.dot(row,b))*I)

    def test_tied_categories_rejected(self):
        w,_=synthetic(3,3,2,1)
        w["U"]=[[0]*3 for _ in range(2)]
        bound=Numeric(w)
        for axes in all_cells(bound.base):
            self.assertTrue(all(not r["accepted"] for r in bound.prove(axes)))

    def test_invalid_axis_or_rival(self):
        w,_=synthetic(3,3,2,1)
        bound=Numeric(w)
        for ax in (([0],[0,1],[1,2]),([0,1],[0],[0]),([-1],[0],[2])):
            with self.assertRaises(ValueError):
                bound.prove(ax)
        for rivals in ([2],[-1],[0,0],[True],[3],[]):
            with self.assertRaises(ValueError):
                bound.prove([[0],[1],[2]],rivals)


if __name__=="__main__":
    unittest.main()
