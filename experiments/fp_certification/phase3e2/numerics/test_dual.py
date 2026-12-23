import unittest
from fractions import Fraction as F
from itertools import product
from random import Random
from experiments.fp_certification.phase3e2.numerics.dual import solve,hull


def brute(axes,alpha,dl,dh,ends,scale):
    # Explicit finite-support minimax. No use of solve() or hull().
    records=set()
    for x in product(*axes):
        for e in product(*ends):
            P=sum(v[0]*r for v,r in zip(x,e,strict=True))
            for d in (dl,dh):
                a=sum(h*b+d*c for h,b,c in x)+d*alpha
                records.add((P-d*scale,a))
    best=min((F(a) for p,a in records if p==0),default=None)
    for left,a in records:
        if left>=0:
            continue
        for right,b in records:
            if right>0:
                v=F(a*right-b*left,right-left)
                if best is None or v<best:
                    best=v
    return best,records


class DualTests(unittest.TestCase):
    def test_hull(self):
        self.assertEqual(hull([(0,9),(2,2),(-1,-4),(0,1),(2,-2)]),
                         [(None,2,-2),(F(-2,3),-1,-4)])

    def test_exhaustive(self):
        rng=Random(9302)
        for repeat in range(75):
            k=2+(repeat%2)
            axes=[[(rng.randint(0,8),rng.randint(-10,10),rng.randint(-5,5))
                   for _ in range(2)] for _ in range(k)]
            axes[0]=[(8,b,c) for h,b,c in axes[0]]
            alpha=rng.randint(-10,10)
            ends=[(6,9)]*k
            dl=sum(min(h for h,b,c in g) for g in axes)
            dh=sum(max(h for h,b,c in g) for g in axes)
            sol=solve(axes,alpha,dl,dh,ends,8)
            best,rows=brute(axes,alpha,dl,dh,ends,8)
            self.assertEqual(best,sol.value)
            self.assertEqual(best,min(a+p*sol.multiplier/8 for p,a in rows))
            for x in product(*axes):
                d=sum(h for h,b,c in x)
                primal=d*alpha+sum(h*b+d*c for h,b,c in x)
                self.assertLessEqual(best,primal)
            signed=min(sum(h*b for h,b,c in x)+d*(alpha+sum(c for h,b,c in x))
                       for d in (dl,dh) for x in product(*axes))
            self.assertGreaterEqual(best,signed)

    def test_reject(self):
        with self.assertRaises(ValueError):
            solve([[(3,0,0)]],1,2,2,[(1,1)],1)
        with self.assertRaises(ValueError):
            solve([[(1,0,0)]],1,0,1,[(1,1)],1)


if __name__=="__main__":
    unittest.main()
