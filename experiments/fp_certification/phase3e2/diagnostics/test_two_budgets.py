"""Check the two-root conflict theorem against enumeration of support pairs."""
from itertools import product
import unittest
from experiments.fp_certification.phase3e2.diagnostics.ferrers import Matrix


def budgets(x,y,r,c):
    return max(p.value+q.value for p,q in product(x,y) if p.rows+q.rows<=r and p.cols+q.cols<=c)


def twice_lp(x,y,r,c):
    # The claimed extreme points are integral or pairs of two half-choices.
    return max(p.value+q.value+a.value+b.value for p,q in product(x,repeat=2)
               for a,b in product(y,repeat=2) if p.rows+q.rows+a.rows+b.rows<=2*r and
               p.cols+q.cols+a.cols+b.cols<=2*c)


class TwoBudgets(unittest.TestCase):
    def test_halves(self):
        A=[[0,0],[1,0]]
        B=[[1,0],[1,1]]
        P=[[0,0],[1,0]]
        x,y=Matrix(A,P).plans(),Matrix(B,P).plans()
        self.assertEqual(budgets(x,y,1,1),1)
        self.assertEqual(twice_lp(x,y,1,1),3)
        for a,b in product(range(1,5),range(1,5)):
            x,y=Matrix(A,[[1,1],[a,1]]).plans(),Matrix(B,[[1,1],[b,1]]).plans()
            for r,c in product(range(3),repeat=2):
                t=twice_lp(x,y,r,c)
                self.assertLessEqual(t,3*budgets(x,y,r,c))
                self.assertLessEqual(t,2*budgets(x,y,r+1,c))
                self.assertLessEqual(t,2*budgets(x,y,r,c+1))

    def test_uniform(self):
        for n in range(2,36):
            x=Matrix([[0]*n]+[[1]*(n-1)+[0]]*(n+1)).plans()
            y=Matrix([[1]*(n-1)+[0]]+[[1]*n]*(n-1)).plans()
            self.assertEqual(budgets(x,y,1,1),n*n-1)
            self.assertEqual(twice_lp(x,y,1,1),n*n-1+2*n*(n-1))


if __name__=="__main__":
    unittest.main()
