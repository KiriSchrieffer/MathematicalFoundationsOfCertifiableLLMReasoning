"""Exact geometric tests only. No stored labels and no learned-model execution."""
from itertools import product
import unittest
import numpy as np

from . import confirm as c
from . import confirm_check as verify


def encode(rows,n,m):
    table=np.full((n+m+2,64),0,np.int64)
    for i in range(n):
        table[i,i]=-32
    for j in range(m):
        table[n+j,:]=16
        for i in range(n):
            table[n+j,i]+=32*((rows[i]>>j)&1)
    axes=[list(range(n)),list(range(m)),[63],[63]]
    ids=[list(range(n)),list(range(n,n+m)),[n+m],[n+m+1]]
    return (0,0,axes,ids,63,None),table


class Confirmation(unittest.TestCase):
    def test_masks(self):
        cells=[]
        for rows in product(range(8),repeat=3):
            state,table=encode(rows,3,3)
            rec=c._cell(state,table,table.copy())
            self.assertEqual(rec["rows"],list(rows))
            oracle=verify.tiny(rows,3)
            for k,exact in enumerate(oracle):
                self.assertLessEqual(rec["lower"][k],exact)
                self.assertEqual(exact,rec["upper"][k])
            cells.append(rec)
        pool=c._pool(cells)
        self.assertEqual(pool["curves"]["upper"][-1],9*256)
        for group in ("competitive","greedy","fixed"):
            self.assertEqual(pool["curves"][group][-1],9*256)

    def test_budget_upper_not_identical(self):
        state,table=encode([7,11],2,4)
        rec=c._cell(state,table,table.copy())
        self.assertEqual((rec["lower"][1],rec["upper"][1]),(3,4))

    def test_last_axis_assignment(self):
        state,table=encode([1<<63,(1<<64)-1],2,64)
        rec=c._cell(state,table,table.copy())
        self.assertEqual(rec["support"],65)
        self.assertEqual(rec["rows"][0],1<<63)
        table[0,0]-=1
        with self.assertRaises(ValueError):
            source=table.copy()
            source[0,0]+=1
            c._cell(state,table,source)

    def test_slicing(self):
        start=[(3,[[0,1],[0,1,2],[0,1,2,3],[5]],[[0,1],[2,3,4],[5,6,7,8],[9]],5)]
        slices=list(c._decompose(start))
        self.assertEqual(len(slices),2)
        self.assertEqual([u[-1] for u in slices],[(0,0),(0,1)])
        self.assertEqual(c._scope([],4)["curves"]["fixed"],[0]*5)
        self.assertIsNone(c._pool([])["worst_vs_upper"]["greedy"])


if __name__=="__main__":
    unittest.main()
