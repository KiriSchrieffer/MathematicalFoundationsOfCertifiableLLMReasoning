"""Independent membership audit. Only tests consult the Phase 3D census."""
from hashlib import sha256
from itertools import product
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fp_certification.phase3d import layout
from experiments.fp_certification.phase3d2 import forest


def residual_ids(seed):
    """Start from the archived outside IDs, subtract every F4-positive window.

    This route never builds a refinement tree or uses the box splitter.
    """
    root = forest.RESULTS
    path = root / f"margins-{seed}.npz"
    report = json.loads(path.with_suffix(".json").read_bytes())
    if sha256(path.read_bytes()).hexdigest() != report["bins_sha256"]:
        raise ValueError("outside census digest")
    with np.load(path, allow_pickle=False) as table:
        ids = table["ids"]
    x = np.stack(np.unravel_index(ids, (64,)*4), axis=1).astype(np.int32)
    q = x[:,3]
    m = x.max(axis=1)
    prefix = x[:,:3]
    low = prefix < m[:,None]
    n = low.sum(axis=1)
    c = np.where(low, prefix, -1).max(axis=1)
    pattern = low @ np.array([1,2,4])
    key = ((((q*64 + m)*4 + n)*65 + c+1)*8 + pattern)
    lookup = np.full(64*64*4*65*8, -1, dtype=np.int32)
    for i,(last,target,k,_,_,cut,bits) in enumerate(layout.rows(seed,"refine")):
        lookup[(((last*64+target)*4+k)*65+cut+1)*8+bits] = i
    owner = lookup[key]
    if (owner < 0).any():
        raise ValueError("unmapped archived input")
    with np.load(root/f"groups-{seed}.npz", allow_pickle=False) as initial:
        covered = initial["refineF4"][owner] > 0
    order = np.argsort(owner)
    offsets = np.searchsorted(owner[order], np.arange(int(owner.max())+2))
    with np.load(root/f"extra-{seed}.npz", allow_pickle=False) as archive:
        for layer in archive.files:
            data = archive[layer]
            for row in data[data[:,-1] > 0]:
                i = row[0]
                positions = order[offsets[i]:offsets[i+1]]
                tokens = prefix[positions]
                inside = np.all((tokens>=row[1:4]) & (tokens<=row[4:7]), axis=1)
                covered[positions[inside]] = True
    return ids[~covered]


class ForestTests(unittest.TestCase):
    def test_domains_match_independent_enumeration(self):
        for seed, nleaves, mass in [(123,14421,50875), (17194,3933,22427), (1951,17893,145567)]:
            cells = forest.leaves(seed)
            self.assertEqual(len(cells), nleaves)
            actual = []
            for g, lo, hi, count, depth, score in cells:
                self.assertTrue(0 <= depth <= 4 and score <= 0 and count > 0)
                prior = len(actual)
                for box in forest.boxes(g,lo,hi):
                    actual.extend(((a*64+b)*64+c)*64+q for a,b,c,q in product(*box))
                self.assertEqual(len(actual)-prior, count)
            self.assertEqual(len(actual), mass)
            self.assertEqual(len(set(actual)), mass)
            self.assertTrue(np.array_equal(sorted(actual), residual_ids(seed)))

    def test_first_hit_and_cut_are_independent(self):
        # The largest low token belongs to S and must be attained. Another
        # position must leave S even if only q itself lies outside S.
        g = (1,5,2,[0,2,4],1,4,5)
        boxes = forest.boxes(g, [0,5,0], [4,5,4])
        items = [x for cell in boxes for x in product(*cell)]
        expected = [(a,5,b,1) for a,b in product(range(5), repeat=2)
                    if max(a,b)==4 and (a in (1,3) or b in (1,3))]
        self.assertEqual(sorted(items), sorted(expected))
        self.assertEqual(forest.boxes(g, [4,5,4], [4,5,4]), [])
        self.assertEqual(forest.boxes(g, [1,5,1], [3,5,3]), [])

    def test_zero_and_multiple_hits(self):
        self.assertEqual(forest.boxes((1,2,0,[],0,-1,0), [2]*3, [2]*3),
                         [[[2],[2],[2],[1]]])
        g = (3,3,3,[0],1,2,7)
        boxes = forest.boxes(g,[0]*3,[2]*3)
        expected = [(*x,3) for x in product(range(3),repeat=3) if 2 in x]
        self.assertEqual(sorted(x for b in boxes for x in product(*b)),expected)
        with self.assertRaises(ValueError):
            forest.boxes((0,3,3,[0],1,2,7), [0]*3, [2]*3)

    def test_integrity_failure_is_fatal(self):
        with patch.dict(forest.MANIFESTS, {123:("0"*64,"0"*64)}):
            with self.assertRaisesRegex(ValueError,"digest"):
                forest.leaves(123)
        with self.assertRaises(ValueError):
            forest.leaves(11130)


if __name__ == "__main__":
    unittest.main()
