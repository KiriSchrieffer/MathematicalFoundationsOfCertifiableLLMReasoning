"""Edge cases and development-only cross-checks of the F0 audit adapter."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.fp_certification.phase3e import truth


class TruthTests(unittest.TestCase):
    def test_thresholds_and_ties(self):
        t = truth.UPPER
        self.assertLessEqual(Fraction(t), Fraction(1, 100))
        self.assertGreater(Fraction(float(np.nextafter(t, np.inf))), Fraction(1, 100))
        status = np.array([1,2,3,3,0,0,0], np.uint8)
        gaps = np.array([-2.,0.,0.,-1.,1.e-10,t,np.nextafter(t,np.inf)],np.float64)
        self.assertEqual(truth._classify(status,gaps).tolist(),
                         [False,False,False,False,True,True,False])
        for flag, gap in ((0,0.),(1,0.),(1,1.),(0,-1.),(2,-1.),(1,float("nan"))):
            with self.assertRaises(ArithmeticError):
                truth._classify(np.array([flag],np.uint8),np.array([gap]))

    def test_archive_never_overwritten(self):
        with tempfile.TemporaryDirectory() as dest:
            file = Path(dest)/"low.npy"
            file.write_bytes(b"do not replace")
            with self.assertRaises(FileExistsError):
                truth.scan({}, Path(dest))
            self.assertEqual(file.read_bytes(), b"do not replace")
            self.assertFalse((Path(dest)/"fail.npy").exists())

    def test_hardware_census_and_dll_reuse(self):
        for seed in (123,1951):
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as tmpdir:
                out = Path(tmpdir)
                report = truth.scan(truth.checker.load_official(seed),out)
                record = json.loads((truth.f0.OUTPUT/f"exhaustive-{seed}.json").read_bytes())
                self.assertEqual(report["fail_sha256"], record["failure_sha256"])
                self.assertEqual(report["status_counts"], record["status_counts"])
                self.assertEqual(report["workers"], 1)
                self.assertEqual(report["strict"]+report["failed"], truth.TOTAL)
                if seed == 1951:
                    self.assertFalse(report["cold_dll"])
                json.dumps(report,allow_nan=False)
                name = truth.margins.HERE/"results"/f"margins-{seed}.npz"
                metadata = json.loads(name.with_suffix(".json").read_bytes())
                self.assertEqual(sum(metadata["inside"]["counts"][:5]),0)
                with np.load(name,allow_pickle=False) as old:
                    ids = old["ids"][(old["bins"]>0) & (old["bins"]<=4)]
                low = np.load(out/"low.npy",allow_pickle=False)
                self.assertTrue(np.array_equal(low,ids))
                self.assertEqual(len(low),report["low"])
                self.assertEqual(low.dtype,np.dtype("<u4"))
                self.assertFalse(np.intersect1d(low, np.load(out/"fail.npy",allow_pickle=False)).size)


if __name__ == "__main__":
    unittest.main()
