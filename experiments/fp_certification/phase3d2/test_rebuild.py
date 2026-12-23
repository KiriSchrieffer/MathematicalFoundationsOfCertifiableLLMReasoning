"""Verify the fresh F4 path, including an interior proposal that does not pass."""
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fp_certification.phase3c import checker
from experiments.fp_certification.phase3d import engine
from experiments.fp_certification.phase3d2 import forest, rebuild


class RebuildTests(unittest.TestCase):
    def test_bit_roundtrip(self):
        for exponent in range(255):
            for significand in (0,1,2**23-1):
                for sign in (0,1):
                    bits = (sign<<31) | (exponent<<23) | significand
                    x = checker.decode(bits)
                    self.assertEqual(rebuild._payload(x), bits if x else 0)

    def test_mask_errors(self):
        with self.assertRaises(checker.Invalid):
            rebuild._partition(np.zeros((64,64,4,64), np.uint8))
        for index in ((10,9,0,9), (4,5,3,4), (1,2,0,1), (1,2,1,2)):
            mask = np.zeros((64,64,4,64),bool)
            mask[index] = True
            with self.assertRaises(checker.Invalid):
                rebuild._partition(mask)

    def test_failed_cubic_interior_group_is_retained(self):
        # Deliberately overoptimistic proposal. A zero checker result must
        # still block the entire inside group and retain its real membership.
        mask = np.zeros((64,64,4,64),bool)
        for m in range(64):
            mask[:m+1,m,0,m] = True
            mask[:m+1,m,1:3,:m] = True
            mask[m,m,3,:m] = True
        interior,outer = rebuild._partition(mask)
        self.assertFalse(outer)
        _,sizes = engine.packed(interior)
        i = interior.index((2,5,2,list(range(5)),0,-1,-1))
        initial = np.ones((len(interior),3),dtype=np.int64)
        initial[:,0] = sizes
        initial[i,2] = 0
        roots,stats = rebuild._residual(None,interior,outer,initial)
        self.assertEqual(roots,[(interior[i],[],[],75,-1,0)])
        self.assertEqual(stats["inside_unresolved"],75)
        self.assertEqual(stats["certified"],64**4-75)

    @unittest.skipUnless(shutil.which(os.environ.get("CXX","g++")), "requires g++")
    def test_development_rebuild_without_result_reads(self):
        w = checker.load_official(123)
        # Load weights before installing the guard. The only material allowed
        # for binning, proving and splitting is w and the native source code.
        read = Path.open

        def guard(path,*args,**kwargs):
            if "results" in path.parts or path.suffix in (".json",".npz",".npy"):
                raise AssertionError(f"attempted archive access {path}")
            return read(path,*args,**kwargs)

        with patch.object(Path,"open",guard), patch.object(np,"load",side_effect=AssertionError):
            roots,c,stats = rebuild.fresh(w)
        self.assertEqual(roots,forest.leaves(123))
        self.assertEqual(stats["remaining"],50875)
        self.assertEqual(stats["certified"],16726341)
        self.assertEqual(c["a"].shape,(64,64,64))
        self.assertTrue(0<stats["exp_pairs"]<64*193**2)
        self.assertEqual(len(stats["levels"]),5)


if __name__ == "__main__":
    unittest.main()
