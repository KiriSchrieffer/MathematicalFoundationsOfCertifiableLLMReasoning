"""Validation not coupled to C++ timings. Recheck all saved domains and adaptive layers."""
import json
from fractions import Fraction as F
from pathlib import Path
import random
import unittest
import numpy as np

from experiments.fp_certification.phase3d import domains, layout, extra, engine, summary

BASE=Path(__file__).parent/"results"


class ComparisonTests(unittest.TestCase):
    def test_population_and_refinement(self):
        for seed in domains.SEEDS:
            original={p:layout.rows(seed,p) for p in (*domains.PARTS,"refine")}
            sizes={p:sum(map(layout.cardinality,gs)) for p,gs in original.items()}
            self.assertEqual(sizes["in"]+sizes["out"],64**4)
            self.assertEqual(sizes["full"],64**4)
            self.assertEqual(sizes["refine"],sizes["out"])
            parents={g[:3]:layout.cardinality(g) for g in original["out"]}
            for g in original["refine"]:
                parents[g[:3]]-=layout.cardinality(g)
            self.assertTrue(all(n==0 for n in parents.values()))
        for bad in ((2,1,0,[],0,-1,-1),(0,3,3,[2],0,-1,-1),(3,3,2,[1,1],0,-1,-1)):
            with self.assertRaises(ValueError):
                engine.packed([bad])

    def test_rounded_edge_domination(self):
        rng=random.Random(34534)
        Q=2**44
        def muldown(x,y):return x*y//Q
        def mulup(x,y):return -((-x*y)//Q)
        def lo(x):return x.numerator*Q//x.denominator
        def hi(x):return -lo(-x)
        for _ in range(1000):
            a,b=[F(rng.randrange(-2**61,2**61),2**54) for i in range(2)]
            C,E=[F(rng.randrange(2**54),2**54) for i in range(2)]
            h=F(rng.randrange(2**80),2**80)
            p=rng.randrange(1,4)
            dl,dh=(1-F(1,2**24))**p,(1+F(1,2**24))**p
            def edge(x,y):
                t=muldown(x,lo(dl) if x>=0 else hi(dh))+y
                return muldown(t,lo(h) if t>=0 else hi(h))
            sep=edge(lo(a),lo(b))-mulup(mulup(hi(C),hi(dh))+hi(E),hi(h))
            joint=edge(lo(a)-hi(C),lo(b)-hi(E))
            exact_sep=h*(min(a*dl,a*dh)+b-C*dh-E)
            exact_joint=h*(min((a-C)*dl,(a-C)*dh)+b-E)
            self.assertGreaterEqual(joint,sep)
            for real,rounded in ((exact_sep,sep),(exact_joint,joint)):
                self.assertGreaterEqual(real*Q,rounded)
                self.assertLess(real*Q-rounded,528)

    def test_ledger_geometry_and_no_false_positives(self):
        for seed in domains.SEEDS:
            report=summary.read(f"extra-{seed}.json")
            with np.load(BASE/f"groups-{seed}.npz",allow_pickle=False) as f:
                first=f["refineF4"]
            with np.load(BASE/f"extra-{seed}.npz",allow_pickle=False) as f:
                records=[(f[str(i)][:,:7],f[str(i)][:,7:],rec["kernel_s"])
                         for i,rec in enumerate(report["levels"])]
            rows=layout.rows(seed,"refine")
            expected=extra.first_groups(rows,np.flatnonzero(first<=0))
            for windows,results,_ in records:
                self.assertTrue(np.array_equal(windows,np.array(list(expected))))
                expected=extra.split(windows,results)
            self.assertEqual(extra.postcheck(seed,rows,first,records),report["levels"])

    def test_recompute_aggregate(self):
        current=json.loads(json.dumps(summary.combine()))
        self.assertEqual(current,json.loads((BASE/"summary.json").read_text("utf8")))


if __name__=="__main__":
    unittest.main()
