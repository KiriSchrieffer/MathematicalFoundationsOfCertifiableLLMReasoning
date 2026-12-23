"""Regression tests for the abstract capacity proof interface."""
import unittest
from ..verification.matrix import check
from ..rectangles import construct


class Rectangles(unittest.TestCase):
    def test_generator(self):
        for data in ([(1,0)], iter([(1,0)]), ((i,0) for i in [1])):
            with self.assertRaises(ValueError):check(2,1,data,(0,(0,),1,1))
        self.assertEqual(check(2,1,iter([(1,0)]),(0,(0,),1,0)),(1,1))

    def test_bad_arguments(self):
        for m,n,bad in ((0,1,[]),(True,1,[]),(1,2,[(0,0),(0,False)]),
                        (1,2,[(1,1)]),(2,2,[(1,-1)]),(2,2,[(0,2.0)])):
            with self.assertRaises(ValueError):check(m,n,bad,0)
        for tree in (False,(1,(0,0),1,1),(False,(0,),1,0),(0,(1.,),1,1),(0,(),0,0)):
            with self.assertRaises(ValueError):check(2,2,[],tree)

    def test_good(self):
        for r,c in ((1,1),(3,9),(8,8),(11,7)):
            holes=[(i,i) for i in range(min(r,c))]
            b=2*len(holes)
            tree=construct(r,c,iter(holes),b)
            cost,loss=check(r,c,iter(holes),tree)
            self.assertLessEqual(cost,b)
            self.assertEqual(loss,len(holes))
