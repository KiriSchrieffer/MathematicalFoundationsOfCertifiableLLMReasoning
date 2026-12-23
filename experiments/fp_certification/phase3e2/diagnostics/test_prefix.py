"""Exhaustive variable-readout checks. No truth informs a certified interval."""
from itertools import product
from random import Random
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3e2.diagnostics.prefix import I,readout,radius


class PrefixTests(unittest.TestCase):
    def test_all_prefixes(self):
        rng=Random(271)
        # Include tails with cancellation, underflow and mixed signs.
        tiny=1
        pool=[0,tiny,-tiny,2**23-1,-(2**23-1),I,-I,I>>24,-(I>>24),3*I//2,-(3*I//2)]
        for n in range(1,7):
            for _ in range(10):
                options=[sorted(set([rng.choice(pool),rng.choice(pool),rng.choice(pool)])) for _ in range(n)]
                Y=[(a[0],a[-1]) for a in options]
                u,v=[[rng.choice(pool) for _ in range(n)] for j in range(2)]
                outputs=[(ref.dot(x,u)-ref.dot(x,v))*I for x in product(*options)]
                for p in range(n):
                    lb,left,right,e1,e2=readout(Y,u,v,p)
                    self.assertEqual(lb,left+right-e1-e2)
                    self.assertLessEqual(lb,min(outputs))
                    if lb>0:
                        self.assertGreater(min(outputs),0)

    def test_prefix_may_not_be_monotone(self):
        # Independent prefix ranges can lose a close pair's shared input.
        Y=[(I,3*I),(I,I)]
        u=[I,I]
        v=[I,0]
        self.assertGreater(readout(Y,u,v,0)[0],0)
        self.assertLess(readout(Y,u,v,1)[0],0)
        for x in [I,2*I,3*I]:
            self.assertEqual(ref.dot([x,I],u)-ref.dot([x,I],v),I)

    def test_final_step_never_part_of_exact_prefix(self):
        for p in (1,2,-1,True):
            with self.assertRaises(ValueError):
                readout([(I,I)],[I],[I],p)
        self.assertLessEqual(readout([(I,I)],[I],[I],0)[0],0)
        self.assertEqual(radius(0),0)
        self.assertEqual(radius(1),1<<148)
        self.assertEqual(radius(1<<298),1<<274)
        with self.assertRaises(ValueError):
            radius(ref.MAX*I+1)


if __name__=="__main__":
    unittest.main()
