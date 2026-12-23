"""Reproduce all development-seed 123 matrices. Do not inspect trial outcomes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.fp_certification.phase3c import checker
from experiments.fp_certification.phase3d import layout
from experiments.fp_certification.phase3e import mechanism as m


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "phase3d" / "results"


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = checker.load_official(123)
        cls.mask = m.rebuild._mask(cls.w)
        cls.groups = m._layout(cls.mask)
        cls.real = m.real.tables(cls.w)

    def test_forced_ambiguous_fallback(self):
        group = next(g for g in self.groups["in"] if g[2] == 0)
        q, label = group[:2]
        x = (label, label, label, q)
        rival = (label+1) % 64
        self.assertGreater(m._upper(self.real, x, rival), 0)
        # The real lower bound is positive but pretend that projection
        # alone could not classify this group. Verify exact DP recovery.
        tentative = np.array([[1, 1, -1, np.ravel_multi_index(x,(64,)*4), rival]], np.int64)
        signs, records, fallbacks = m._real(self.w, {128:self.real}, "in", [group], tentative)
        self.assertEqual(signs.tolist(),[1])
        self.assertEqual(fallbacks,1)
        self.assertEqual(m.witnesses({"witnesses":records}).shape,(0,4))

    def test_stale_mask_rejected(self):
        with self.assertRaisesRegex(checker.Invalid, "changed mask"):
            m.run(self.w, "wrong", np.array([], np.uint32))

    def test_all_archived_domains(self):
        official = json.loads((ROOT/"phase3d2"/"results"/"fresh-123.json").read_bytes())["evidence"]
        paired = json.loads((OLD/"paired-123.json").read_bytes())
        with np.load(OLD/"margins-123.npz", allow_pickle=False) as archive:
            ids,bins = archive["ids"],archive["bins"]
        failed = ids[bins==0]
        low = ids[(bins>0)&(bins<5)]
        summary = m.run(self.w,official["mask_sha256"],failed,low_ids=low)
        self.assertEqual(summary["weight_sha256"],official["weight_sha256"])
        json.dumps(summary, allow_nan=False)
        for part,rec in summary["partitions"].items():
            self.assertEqual(self.groups[part],layout.rows(123,part))
            filename = "real-refine-123.json.gz" if part=="refine" else "real-123.json.gz"
            labels = np.array(json.loads(gzip.decompress((OLD/filename).read_bytes()))[part],np.int8)
            self.assertEqual(sha256(labels.tobytes()).hexdigest(),rec["methods"]["R"]["signs_sha256"])
            examples = m.witnesses(rec)
            self.assertTrue(np.array_equal(examples[:,0],np.flatnonzero(labels==-1)))
            for idx,number,rival,bits in examples.tolist():
                group=self.groups[part][idx]
                x=tuple(map(int,np.unravel_index(number,(64,)*4)))
                self.assertEqual(bits,128)
                self.assertTrue(m._member(group,x))
                self.assertNotEqual(max(x),rival)
                self.assertLessEqual(m._upper(self.real,x,rival),0)
            for name,method in rec["methods"].items():
                expected=paired["comparison"][part]["methods"][name]
                self.assertEqual(method["inputs"], expected["inputs"])
                self.assertEqual(method["low"],sum(expected["accepted_bins"][1:5]))
                if name!="R":
                    self.assertEqual(method["f0_failure_overlap"],0)
                    prior=paired["results"][part]["methods"][name]["sha256"]
                    self.assertEqual(method["matrix_sha256"],prior)


if __name__=="__main__":
    unittest.main()
