from copy import deepcopy
from fractions import Fraction
from itertools import product
from functools import lru_cache
from random import Random
import unittest
from unittest.mock import patch

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3c.checker import load_official
from experiments.fp_certification.phase3d2.test_half import all_cells,trace
from experiments.fp_certification.phase3e2.numerics import numeric, signed, verify

I=ref.ONE
Q=1<<40


def _check(test,w,mode):
    prod=numeric.Numeric(w,mode=mode)
    chk=verify.Checker(w,bound=prod.base)
    counts=dict(cells=0,inputs=0,classes=0,pair_visits=0,focus=0,positive=0)
    for axes in all_cells(prod.base):
        records=prod.prove(axes)
        counts["cells"]+=1
        counts["classes"]+=len(records)
        counts["focus"]+=sum("focus" in a for a in records)
        test.assertTrue(chk.verify(axes,None,records))
        for x in product(*axes):
            _,_,D,_,_,_,_,y=trace(w,x)
            counts["inputs"]+=1
            for record in records:
                gap=y[max(x)]-y[record["rival"]]
                test.assertLessEqual(record["weighted"]*I**2,D*gap*Q)
                test.assertLessEqual(record["lower"]*I,gap*Q)
                for mode_name in ("dual","focus"):
                    if mode_name in record:
                        test.assertLessEqual(record[mode_name]["weighted"]*I**2,D*gap*Q)
                if record["accepted"]:
                    test.assertGreater(gap,0)
                    counts["positive"]+=1
                counts["pair_visits"]+=1
    return counts


def direct_error(lo,hi,x,y):
    return [(ref.rn(a+b)-a-b)*I for a in range(lo,hi+1,verify._minstep(lo,hi))
            for b in range(x,y+1,verify._minstep(x,y))]


class ReplayTests(unittest.TestCase):
    def test_differential(self):
        with patch.object(ref,"exp_negative",lru_cache(None)(ref.exp_negative)):
            for d,v,k in ((1,3,2),(2,3,3),(4,4,3),(2,5,4),(4,4,5)):
                for rep in range(3):
                    with self.subTest(d=d,v=v,k=k,rep=rep):
                        _check(self,synthetic(v,k,d,rep)[0],"full")

    def test_sign_extrema(self):
        rng=Random(230)
        for _ in range(3500):
            def segment():
                shift=rng.randrange(0,252)
                raw=rng.choice((1,-1))*rng.randrange(2**23,2**24-40)
                return raw<<shift,(raw+rng.randint(0,10))<<shift
            a,b=segment()
            c,d=segment()
            lo,hi=signed._add_error(a,b,c,d)
            self.assertEqual((lo,hi),verify.add_error(a,b,c,d))
            actual=direct_error(a,b,c,d)
            self.assertLessEqual(lo,min(actual))
            self.assertGreaterEqual(hi,max(actual))

    def test_invalid(self):
        w=synthetic(4,4,4,5)[0]
        obj=numeric.Numeric(w,mode="full")
        chk=verify.Checker(w)
        axes=next(a for a in all_cells(obj.base) if any(len(t)>1 for t in a))
        noted=obj.prove(axes)
        self.assertTrue(chk.verify(axes,None,noted))
        cases=[]
        for key,val in (("rival",-1),("weighted",noted[0]["weighted"]+1),
                        ("accepted",int(noted[0]["accepted"])), ("prefix_cut",4),
                        ("lattice_cut",True),("unknown",0),("box",noted[0]["box"]-1)):
            x=deepcopy(noted)
            x[0][key]=val
            cases.append(x)
        cases.extend((noted[1:],noted+[noted[0]],list(reversed(noted))))
        for key,val in (("anchor",-1),("columns",[0]*4),("multiplier",[1,0]),
                        ("multiplier",[True,1]),("weighted",noted[0]["focus"]["weighted"]+1)):
            x=deepcopy(noted);x[0]["focus"][key]=val;cases.append(x)
        for x in cases:
            with self.assertRaises((ValueError,ArithmeticError)):
                chk.verify(axes,None,x)

    def test_terminal_witness(self):
        w=load_official(1951)
        obj=numeric.Numeric(w)
        chk=verify.Checker(w)
        for t in ([1,4],[2,5],[6,9],[7,8],[1,2,4,5,6,7,8,9]):
            axes=[[13],[21],t,[23]]
            records=obj.prove(axes)
            self.assertTrue(chk.accepts(axes,None,records))
            self.assertLess(obj.base.prove(axes,[21])[0]["weighted"],0)
            for x in product(*axes):
                _,_,D,_,_,_,_,y=trace(w,x)
                for r in records:
                    delta=y[23]-y[r["rival"]]
                    self.assertLessEqual(r["weighted"]*I**2,delta*D*Q)
                    self.assertLessEqual(r["lower"]*I,delta*Q)


if __name__=="__main__":
    unittest.main()
