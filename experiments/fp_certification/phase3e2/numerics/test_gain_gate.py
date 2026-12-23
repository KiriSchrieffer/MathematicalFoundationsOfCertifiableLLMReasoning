"""Direct checks of pre-F4 bounds and the constrained, non-enumerating DP."""
from collections import defaultdict
from itertools import product
from random import Random
import unittest

from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d2.test_half import all_cells
from experiments.fp_certification.phase3d2.half import Bound
from experiments.fp_certification.phase3e2.numerics import gain_gate as gg, gaps
from experiments.fp_certification.phase3e2.numerics.test_denominator_family import negative,positive,axes


class PreF4(unittest.TestCase):
    def check_set(self,rows,s):
        g=min(t[0] for t in rows)
        e=max(t[1] for t in rows)
        p=min(x-y for x,y,z in rows)
        q=min(x-y+z for x,y,z in rows)
        estimate=gg.interval(s)
        self.assertEqual(estimate.paths,len(rows))
        self.assertEqual(estimate.separate,g-e)
        self.assertEqual(estimate.mismatch,p>g-e)
        self.assertLessEqual(estimate.token_lo,p)
        self.assertGreaterEqual(estimate.token_hi,p)
        self.assertLessEqual(estimate.joint_lo,q)
        self.assertGreaterEqual(estimate.joint_hi,q)
        self.assertEqual(estimate.tied_joint,estimate.joint_lo==estimate.joint_hi)

    def test_random_runner_up(self):
        rng=Random(422)
        for repeat in range(500):
            data=[[(rng.randint(-5,5),rng.randrange(11),rng.randrange(3)) for _ in range(rng.randint(1,5))]
                  for _ in range(rng.randint(2,4))]
            options=[gg.choice(gg.atom(*r) for r in row) for row in data]
            s=gg.series(options)
            paths=[tuple(map(sum,zip(*x))) for x in product(*data)]
            self.check_set(paths,s)
            explicit=gg.choice(gg.atom(*z) for z in paths)
            self.assertEqual(s,explicit)
            tighter=gg.independent(options)
            self.assertLessEqual(tighter.joint_lo,min(g-e+z for g,e,z in paths))
            self.assertGreaterEqual(tighter.joint_hi,min(g-e+z for g,e,z in paths))

    def test_unresolved_is_necessary(self):
        # Identical separated summaries, different joint truth.
        # Even the two full one-dimensional histograms agree.
        rows=[(0,0,0),(4,4,0),(1,0,0),(4,3,0)]
        plus=[(0,0,0),(4,4,0),(1,3,0),(4,0,0)]
        l,h=(gg.choice(gg.atom(*z) for z in arr) for arr in (rows,plus))
        for i in range(3):
            self.assertEqual(sorted(t[i] for t in rows),sorted(t[i] for t in plus))
        self.assertEqual(l,h)
        self.assertNotEqual(min(a-b for a,b,z in rows),min(a-b for a,b,z in plus))
        shifted=[(a+1,b,z) for a,b,z in rows]
        s=gg.interval(gg.choice(gg.atom(*z) for z in shifted))
        self.assertEqual(gg.decision([s],1),"unresolved")

    def test_direction_bounds(self):
        for n,k,d in ((3,3,2),(4,3,2),(4,4,3)):
            w=synthetic(n,k,d,3)[0]
            ctx=gg.SignalGate(w)
            exact=gaps.Gaps(w)
            self.assertEqual(exact.loss,ctx.loss44)
            for rows in all_cells(Bound(w)):
                for est,ref in zip(ctx.product(rows),exact.exact(rows,False),strict=True):
                    self.assertEqual(est.separate,ref["F3"])
                    self.assertTrue(est.token_lo<=ref["shared"]<=est.token_hi)
                    self.assertTrue(est.joint_lo<=ref["F4"]<=est.joint_hi)

    def test_zero_gain_and_gain(self):
        for args,decision in ((negative(6,13421782),"neither"),
                              (negative(6,13421783),"joint_only"),(positive(),"joint_only")):
            g=gg.SignalGate(args[0])
            self.assertEqual(gg.decision(g.product(axes),g.unit),decision)

    def test_constrained_dag(self):
        for rep in (0,3):
            w=synthetic(4,4,3,rep)[0]
            ctx=gg.SignalGate(w)
            for q,m,n,S,mode,cut,pattern in ((1,3,2,[0,1],1,-1,-1),
                    (1,3,2,[0,1],0,-1,-1),(3,3,3,[],1,2,7),
                    (1,3,2,[0],1,1,3),(2,2,0,[],0,-1,-1)):
                group=(q,m,n,S,mode,cut,pattern)
                outputs=ctx.constrained(group)
                by_M=defaultdict(list)
                for x in product(range(4),repeat=4):
                    low=[t for t in x[:-1] if t<m]
                    if (x[-1]!=q or max(x)!=m or len(low)!=n or
                            bool(mode)!=any(t not in S for t in low) or
                            cut>=0 and max(low,default=-1)!=cut or
                            pattern>=0 and sum((t<m)<<i for i,t in enumerate(x[:-1]))!=pattern):
                        continue
                    M=max(ctx.model.scores[q][i][t] for i,t in enumerate(x))
                    by_M[M].append(x)
                self.assertEqual(set(by_M),set(outputs))
                for M,tokens in by_M.items():
                    paths=[ctx.product([[t] for t in x]) for x in tokens]
                    for j,pred in enumerate(outputs[M][1]):
                        vals=[p[j].joint_lo for p in paths]
                        self.assertTrue(pred.joint_lo<=min(vals)<=pred.joint_hi)
                        self.assertEqual(pred.paths,len(tokens))


if __name__=="__main__":
    unittest.main()
