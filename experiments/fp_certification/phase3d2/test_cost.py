"""Check the forest budget recurrence, geometry and archived F4 accounting."""
import itertools
import json
import unittest

import numpy as np

from experiments.fp_certification.phase3d2 import cost


class RefinementTests(unittest.TestCase):
    def test_budget_curve_matches_all_ancestor_closed_selections(self):
        # A zero-gain decision can be necessary to unlock the best descendant.
        nodes = [cost.Split(40, 2, children=[1, 2]), cost.Split(20, 2, gain=7, children=[3]),
                 cost.Split(20, 1, gain=15), cost.Split(10, 3, gain=5),
                 cost.Split(15, 1, gain=6, children=[5]), cost.Split(6, 2, gain=1)]
        available = sum(n.cost for n in nodes)
        expected = [0]*(available+1)
        for active in itertools.product((0, 1), repeat=len(nodes)):
            if any(not active[i] and any(active[c] for c in n.children) for i,n in enumerate(nodes)):
                continue
            spent = sum(n.cost*b for n,b in zip(nodes,active,strict=True))
            reward = sum(n.gain*b for n,b in zip(nodes,active,strict=True))
            for budget in range(spent,available+1):
                expected[budget] = max(expected[budget],reward)
        self.assertEqual(cost.optimum(nodes,[0,4],available).tolist(),expected)
        self.assertEqual(cost.optimum(nodes,[0,4],0).tolist(),[0])
        with self.assertRaises(ValueError):
            cost.optimum([cost.Split(1,0)], [0], 2)

    def test_no_priority_lookahead_and_atomic_siblings(self):
        nodes=[cost.Split(10,2,gain=10,low=7),cost.Split(30,3,gain=0,children=[2]),
               cost.Split(20,2,gain=20,low=3)]
        roots=[0,1]
        self.assertEqual(cost.schedule(nodes,roots,2,True)["windows"],0)
        self.assertEqual(cost.schedule(nodes,roots,3,True)["new_inputs"],0)
        self.assertEqual(cost.schedule(nodes,roots,3,False)["new_inputs"],10)
        self.assertEqual(cost.schedule(nodes,roots,5,True)["new_inputs"],20)
        nodes[1].gain, nodes[1].low=8,8
        self.assertEqual(cost.schedule(nodes,roots,3,True)["new_inputs"],8)
        self.assertEqual(cost.schedule(nodes,roots,3,False)["new_inputs"],10)

    def test_anchor_and_split(self):
        for pattern in range(1,8):
            for cut in (0,1,2):
                row=(2,3,pattern.bit_count(),[],1,cut,pattern)
                children=cost.group_windows(row)
                slots=[list(range(cut+1)) if pattern&(1<<k) else [3] for k in range(3)]
                for x in itertools.product(*slots):
                    hits=[win for win in children if all(win[i]<=x[i]<=win[i+3] for i in range(3))]
                    self.assertEqual(len(hits),int(cut in x))
                    if hits and hits[0][:3]!=hits[0][3:]:
                        sub=cost.group_windows(row,hits[0])
                        self.assertEqual(sum(all(w[i]<=x[i]<=w[i+3] for i in range(3)) for w in sub),1)

    def test_pure_mixed_accounting(self):
        sizes,fail,low=map(np.asarray,([2,3,5,1],[0,1,5,0],[1,2,0,0]))
        result=cost.bins_to_counts(sizes,fail,low,np.asarray([True,False,False,False]))
        self.assertEqual((result["oracle"],result["mixed_correct"],result["covered"]),(3,2,2))
        self.assertEqual(result["mixed_groups"],1)
        with self.assertRaises(ArithmeticError):
            cost.bins_to_counts(sizes,fail,low,np.asarray([False,True,False,False]))

    def test_cost_archive(self):
        archive=json.loads((cost.HERE/"results"/"cost.json").read_text("utf8"))
        self.assertEqual(cost.audit(),archive)


if __name__=="__main__":
    unittest.main()
