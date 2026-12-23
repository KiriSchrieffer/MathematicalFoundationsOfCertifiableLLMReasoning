"""Check the serialized proof boundary and negative controls."""
import ast
import json
from pathlib import Path
import unittest

from .arithmetic import ONE
from . import boundaries, certificate, checker, mutations
from .propose import propose

ROOT = Path(__file__).resolve().parent


class CertificateTests(unittest.TestCase):
    def test_mutations(self):
        actual = mutations.audit()
        self.assertEqual(actual["invalid_rejected"], 27)
        self.assertEqual(actual, json.loads((ROOT/"results"/"mutations.json").read_text("utf-8")))

    def test_boundary_traces(self):
        self.assertEqual(boundaries.run(), json.loads((ROOT/"results"/"boundaries.json").read_text("utf-8")))

    def test_raw_bits_and_grid(self):
        for bits, expected in ((0, 0), (0x80000000, 0), (1,1), (0x80000001,-1),
                               (0x3f800000, ONE), (0x7f7fffff, checker.MAX)):
            self.assertEqual(checker.decode(bits), expected)
        for bits in (0x7f800000, 0xff800000, 0x7fc00001):
            with self.assertRaises(checker.Invalid):
                checker.decode(bits)
        with self.assertRaises(checker.Invalid):
            checker.validate({"E": [[0]]})
        w = checker.load_official(123)
        w["E"][0][0] = ONE+1
        with self.assertRaises(checker.Invalid):
            checker.validate(w)

    def test_mixed_groups_and_last_token(self):
        # Includes the n=0 sentinel, q<m, holes in S and a repeated maximum.
        w = dict(E=[[ONE], [ONE], [ONE], [ONE]], P=[[0]]*4,
                 Q=[[0]], K=[[0]], V=[[0]], O=[[0]], U=[[0, 0, 0, ONE]])
        groups = [(2, 3, 0, []), (2, 3, 2, [0, 2]), (3, 3, 3, [0, 2])]
        claims = propose(w, groups)
        verified = certificate.verify(w, certificate.serialize(w, claims))
        self.assertEqual(verified["certified"], 1+3*2**2+2**3)
        self.assertEqual(verified["domain"], 4**4)
        self.assertEqual(verified["rival_checks"], 9)
        with self.assertRaises(checker.Invalid):
            certificate.verify(w, certificate.serialize(w, []))

    def test_no_generator_dependencies_in_proof_path(self):
        for file in ("checker.py", "arithmetic.py", "certificate.py"):
            tree = ast.parse((ROOT/file).read_text("utf8"))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Assert)
                if isinstance(node, ast.ImportFrom) and node.level:
                    self.assertIn(node.module, ("checker", "arithmetic"))
                if isinstance(node, ast.Import):
                    for name in node.names:
                        self.assertNotIn(name.name.split(".")[-1], ("propose","preflight","small"))


if __name__ == "__main__":
    unittest.main()
