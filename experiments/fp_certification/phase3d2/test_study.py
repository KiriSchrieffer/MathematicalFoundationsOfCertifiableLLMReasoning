import gzip
import json
import unittest
from unittest.mock import patch
from itertools import product
from fractions import Fraction as F
import numpy as np

from experiments.fp_certification.phase3d2 import (ablation, half, cells, fresh,
                                                   experiment, summarize)
from experiments.fp_certification.phase3c.checker import Kernel
from experiments.fp_certification.phase3c.arithmetic import ONE, forward
from experiments.fp_certification.phase3d2.experiment import ROOT


class StudyTests(unittest.TestCase):
    def test_strict_non_singleton_separation(self):
        for step in (0,1,2,233,2**16,2**20,2**21-1,2**21):
            t=3*ONE//2+step*(ONE>>23)
            w=dict(E=[[5*ONE//2],[2*t],[0]],P=[[0],[0]],Q=[[0]],K=[[0]],
                   V=[[ONE]],O=[[ONE]],U=[[0,ONE-(ONE>>23),ONE]])
            axes=[[0,1],[2]]
            bound=half.Bound(w)
            self.assertTrue(all(r["weighted"]>0 for r in bound.prove(axes)))
            with patch.object(half,"half",ablation.mixed):
                self.assertLess(bound.prove(axes)[1]["weighted"],0)
            self.assertLess(Kernel(w).evaluate(2,2,1,[0,1])[0][1][1],0)
            for x in product(*axes):
                y=forward(w,x)
                self.assertGreater(y[2],max(y[:2]))

    def test_gate_slack(self):
        u=F(1,1<<24)
        self.assertLess(128*(18*u+4*u**3)+4*518*F(1,1<<44),F(-cells.GATE,cells.Q))

    def test_signal_split_is_locally_optimal(self):
        edge=np.full((7,64),100,dtype=np.int64)
        edge[:,1]=[-17,17,36,8,12,24,0]
        opts=[[0,1,2],[0,1,2],[3],[3]]
        block=(0,opts,[[0,1,2],[3,4,5],[6],[6]],3)
        score=cells.bounds([block],edge)[0]
        left,right=cells.bisect(block,score,edge,"signal")
        self.assertEqual(left[1][0],[0])
        self.assertEqual(right[1][0],[1,2])
        self.assertGreaterEqual(cells.bounds([right],edge)[0,1],cells.THRESHOLD)
        self.assertEqual(set(product(*opts)),set(product(*left[1]))|set(product(*right[1])))

    def test_unknown_candidate_is_kept(self):
        raw=[((2,5,2,list(range(5)),0,-1,-1),[],[],75,-1,0)]
        scores=[[[0]*64 for _ in range(4)] for _ in range(64)]
        items=[x for _,axes,q,m,M in fresh.all_cells(raw,scores) for x in product(*axes)]
        self.assertEqual(len(set(items)),75)
        self.assertEqual(len(items),75)
        self.assertTrue(all(x[-1]==2 and max(x)==5 for x in items))

    def test_counting_evidence_inheritance(self):
        # Parent rescue inherited on both children, one of which now passes F4.
        rows=[[0,0,[[0,1],[1],[2],[3]],0,1,2,-1,0],
              [0,1,[[0],[1],[2],[3]],1,1,1,34,45],
              [0,1,[[1],[1],[2],[3]],0,0,1,-1,0]]
        self.assertEqual(fresh.count(rows,64**4-2)[-1][2:],[64**4-1,64**4])

    def test_rebuild_receipts(self):
        for seed in experiment.SEEDS:
            result=json.loads((ROOT/"results"/f"fresh-{seed}.json").read_bytes())
            self.assertTrue(result["development_match"])
            self.assertTrue(fresh.check_development(result,seed))
            for strategy in experiment.POLICIES:
                doc=json.loads(gzip.decompress((ROOT/"results"/f"{strategy}-{seed}.json.gz").read_bytes()))
                levels=fresh.count(doc["records"],result["evidence"]["prior"])
                self.assertEqual(levels,result["evidence"]["policies"][strategy]["levels"])

    def test_full_geometry_and_policy_aggregation(self):
        saved=json.loads((ROOT/"results"/"summary.json").read_bytes())
        self.assertEqual(experiment.wire(summarize.totals()),experiment.wire(saved))


if __name__=="__main__":
    unittest.main()
