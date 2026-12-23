import unittest

from itertools import product
from .examples import arbitrary, staircase, diagonal, needle, verify


class NetworkTests(unittest.TestCase):
    def test_actual_f4_all_three_by_three(self):
        count=0
        for rows in product(range(8),repeat=3):
            w,axes=arbitrary(rows,3,4,8)
            count+=verify(w,axes,list(rows))
        self.assertEqual(count,4608)

    def test_full_shape(self):
        rows=[20,3,13,18,13,7]
        self.assertEqual(verify(*arbitrary(rows,5),rows),30)
        self.assertEqual(verify(*diagonal(4),[1,2,4,8]),16)
        self.assertEqual(verify(*needle(4,5,2,3),[0,0,8,0]),20)
        self.assertEqual(verify(*staircase(4,[0,1,3,4]),[1,3,3,7]),16)


if __name__=="__main__":
    unittest.main()
