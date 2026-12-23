"""Recheck event counts, pairing, macro averaging and the locked decision rule."""
from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np

from experiments.fp_certification.phase3e import report as r


class PairedTests(unittest.TestCase):
    def test_bootstrap_hand_computation(self):
        idx=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=int)
        stats=r.comparison([1.,3.],idx)
        self.assertAlmostEqual(stats["mean"],2.)
        self.assertTrue(np.allclose(stats["ci95"],[1.075,2.925]))
        missing=r.comparison([None,5],idx)
        self.assertEqual(missing["undefined"],1)
        self.assertEqual(missing["bootstrap_defined"],3)
        self.assertEqual(missing["ci95"],[5.,5.])
        self.assertIsNone(r.comparison([None,None],idx)["mean"])

    def test_development_recovery(self):
        rows=[]
        for seed in (123,17194,1951):
            row,case=r.read_model(r.ROOT/"official"/str(seed))
            self.assertEqual(row["status"],"complete")
            self.assertEqual(row["signal_H"]-row["signal_F4"],row["diff_H"])
            self.assertEqual(row["signal_H"]-row["middle_H"],row["diff_split"])
            for m in r.POLICIES:
                self.assertGreater(row[m+"_branches"],row[m+"_added_cells"])
                self.assertLessEqual(row[m+"_charged_s"],row["proof_wall_s"])
            rows.append(row)
        out=r.group(rows)["totals"]
        self.assertEqual(out["signal_H"],50161662)
        self.assertEqual(out["diff_split"],6129)
        self.assertEqual(out["diff_H"],111)
        self.assertEqual(out["H_gain_multi"],107)

    def test_strict_interval_and_thresholds(self):
        x=r.read_model(r.ROOT/"official"/"123")[0]
        results={"prospective":r.group([x]*32,True),"official":r.group([x])}
        self.assertTrue(r.decisions(results)["split"]["reproducible"])
        self.assertTrue(r.decisions(results)["H"]["practical"])
        results["prospective"]["metrics"]["H_net_pp"]["ci95"][0]=0
        self.assertFalse(r.decisions(results)["H"]["reproducible"])
        results["official"]["totals"]["false_accepted"]=1
        self.assertFalse(r.decisions(results)["split"]["reproducible"])

    def test_isolation_zero_coverage(self):
        row=r.read_model(r.ROOT/"official"/"123")[0]
        z=r.group([row,dict(status="isolated")])
        self.assertAlmostEqual(z["complete_coverage_pct"],2*z["full_coverage_pct"]["signal_H"])
        self.assertEqual(z["missing"],1)

    def test_full_ledger_if_available(self):
        p=Path(r.ROOT).parent/"report"/"summary.json"
        if not p.exists():
            self.skipTest("final summary not written yet")
        saved=r.read(p)
        doc,rows,detail,curves,sizes=r.collect()
        self.assertEqual(doc,saved)
        self.assertEqual(len(rows),183)
        self.assertEqual(len(curves),32)
        self.assertEqual(len(detail),doc["cohorts"]["official"]["complete"]*8+
                         doc["cohorts"]["prospective"]["complete"]*8)
        self.assertTrue(sizes)


if __name__=="__main__":
    unittest.main()
