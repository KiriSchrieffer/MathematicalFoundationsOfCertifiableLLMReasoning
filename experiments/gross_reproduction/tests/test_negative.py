"""Small adversarial cases. No writes to the existing experiment or author data."""
import json
import math
import tempfile
import types
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import base
from proofs import cubic, sub
from verification import check, reference, stable, subcheck
from verification.brute import direct_logits


def constant(target=3, v=4, d=4, length=4):
    """Only the first coordinate of the skip path contributes to logits."""
    w = {t: np.zeros((d, d)) for t in "QKVO"}
    w.update(E=np.zeros((v, d)), P=np.zeros((length, d)), U=np.zeros((d, v)))
    w["E"][:, 0] = 1
    w["U"][0, target] = 1
    return w


class TestBindings(unittest.TestCase):
    def test_reject_substituted_seed_or_position_weights(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("models").mkdir()
            file = Path("models/4-4-17.npz")
            manifest = Path("models/4-4.json")
            w = constant(d=32)
            np.savez(file, **w)
            info = dict(seed=17, file=file.as_posix(), sha256=base.digest(file))
            def store(record):
                manifest.write_text(json.dumps({"models": {"17": record}}))
            store(info)
            _, loaded, _, _ = base.load_model("4-4", 17)
            np.testing.assert_array_equal(loaded["P"], w["P"])
            store(dict(info, seed=18))
            with self.assertRaises(AssertionError):
                base.load_model("4-4", 17)
            store(info)
            w["P"][-1, 0] = -2
            np.savez(file, **w)
            with self.assertRaises(AssertionError):
                base.load_model("4-4", 17)


class TestCubic(unittest.TestCase):
    def test_reject_infeasible_groups(self):
        w = constant()
        mask = cubic.construct(w)
        valid = check.check_groups(w, mask, [])
        self.assertEqual(valid["accepted"], 4**4 - 3**4)
        self.assertEqual(stable.check(w, mask), valid["accepted"])
        # q>m, q<m with all prefixes lower, wrong zero-count sentinel,
        # t=m or t>m offered as strictly smaller.
        for index in [(3, 2, 1, 0), (1, 3, 3, 1), (0, 3, 0, 1),
                      (0, 3, 1, 3), (0, 2, 1, 3)]:
            with self.subTest(index=index):
                corrupt = mask.copy()
                corrupt[index] = True
                with self.assertRaises(AssertionError):
                    check.check_groups(w, corrupt, [])
                with self.assertRaises(ValueError):
                    stable.check(w, corrupt)
        for invalid in (mask.astype("uint8"), mask[..., :-1]):
            with self.assertRaises(AssertionError):
                check.check_groups(w, invalid, [])

    def test_noncontiguous_token_sets_and_failure_membership(self):
        w = constant()
        mask = np.zeros((4, 4, 4, 4), bool)
        mask[0, 3, 2, [0, 2]] = True
        mask[0, 3, 0, 3] = True
        # Inject an inconsistent failure log. An excluded token remains outside.
        info = check.check_groups(w, mask, np.array([[1, 0, 3, 0]]))
        self.assertEqual(info["accepted"], math.comb(3, 2)*2**2 + 1)
        self.assertEqual(stable.check(w, mask), info["accepted"])
        for seq in ([2, 3, 0, 0], [3, 3, 3, 0]):
            with self.assertRaisesRegex(AssertionError, "accepted failed sequence"):
                check.check_groups(w, mask, np.array([seq]))

    def test_missing_competitor_even_without_a_failure_log(self):
        w = constant()
        w["U"][0, 1] = 2
        scores = direct_logits(w, np.array([[3, 3, 3, 3]]))[0]
        self.assertGreater(scores[3], max(scores[0], scores[2]))
        self.assertLess(scores[3], scores[1])
        for index in [(3, 3, 0, 3), (3, 3, 1, 1), (3, 3, 3, 1)]:
            # A verifier omitting class 1 would accept. Independent verification
            # derives every rival from U, including in the all-lower-prefix case.
            forged = np.zeros((4, 4, 4, 4), bool)
            forged[index] = True
            with self.assertRaises(AssertionError):
                check.check_groups(w, forged, [])
            with self.assertRaises(ArithmeticError):
                stable.check(w, forged)

    def test_stale_certificate_and_dangerously_small_margin(self):
        w = constant()
        original = cubic.construct(w)
        check.check_groups(w, original, [])
        w["P"][-1, 0] = -2
        with self.assertRaises(AssertionError):
            check.check_groups(w, original, [])
        with self.assertRaises(ArithmeticError):
            stable.check(w, original)
        w = constant()
        w["U"][0, 3] = 1e-12
        tiny = cubic.construct(w)
        self.assertTrue(tiny.any())
        with self.assertRaises(AssertionError):
            check.check_groups(w, tiny, [], guard=1e-10)
        with self.assertRaises(ArithmeticError):
            stable.check(w, tiny)

    def test_position_mass_cancellation_witness(self):
        record = json.loads(Path("results/position-witness.json").read_bytes())
        w = {k: np.array(t, dtype=float) for k, t in record["weights"].items()}
        x = np.indices((2,)*9).reshape(9, -1).T
        pred = direct_logits(w, x).argmax(1)
        self.assertEqual(int((pred == x.max(1)).sum()), record["correct"])
        self.assertGreater(record["claimed"], record["correct"])
        np.testing.assert_allclose(direct_logits(w, np.array([record["x"]]))[0], record["logits"],
                                   rtol=0, atol=1e-12)
        # Recreate the offending groups independently of host-specific
        # cancellation in the old mass subtraction. Both must be refused.
        for seq in record["false_accepted_inputs"]:
            self.assertNotEqual(direct_logits(w, np.array([seq])).argmax(), max(seq))
            forged = np.zeros((2, 2, 9, 2), bool)
            forged[seq[-1], 1, seq[:-1].count(0), 0] = True
            with self.assertRaises(ArithmeticError):
                stable.check(w, forged)

    def test_large_domain_integer_count(self):
        # Group cardinalities beyond uint64 without enumerating any sequence.
        w = constant(target=15, v=16, length=20)
        mask = cubic.construct(w)
        count = stable.check(w, mask)
        self.assertIs(type(count), int)
        self.assertEqual(count, 16**20 - 15**20)


class TestLowRank(unittest.TestCase):
    def test_cancellation_for_all_replaced_slots(self):
        # Starting with m at every prefix position and then subtracting
        # three large terms can round a positive numerator to a negative one.
        w = constant(target=0, v=2, d=3)
        w["E"][1, 1:] = 1.
        w["P"][:, 1] = np.array([-.5, .5, -1., -60.]) / 60
        w["Q"][0, 0] = 1.
        w["K"][1, 0] = math.sqrt(3)*60
        w["V"] = np.eye(3)
        w["O"][2, 0] = -2.
        logits = direct_logits(w, np.array([[0, 0, 0, 1]]))[0]
        self.assertGreater(logits[0] - logits[1], .44)
        self.assertFalse(subcheck.exact_group(w, q=1, m=1, n=3, last=0))

    def test_exact_group_against_all_members(self):
        w = constant()
        rng = np.random.default_rng(4321)
        w = {k: rng.normal(scale=.4, size=x.shape) for k, x in w.items()}
        x = np.indices((4,)*4).reshape(4, -1).T
        logits = direct_logits(w, x)
        for m in range(1, 4):
            lower = x[:, :-1] < m
            margin = logits[:, m] - np.delete(logits, m, axis=1).max(1)
            for q in range(m+1):
                for n in range(4):
                    for last in range(m):
                        inside = ((x.max(1) == m) & (x[:, -1] == q)
                                  & (lower.sum(1) == n)
                                  & ((x[:, :-1] <= last) | ~lower).all(1))
                        if inside.any():
                            self.assertEqual(subcheck.exact_group(w, q, m, n, last),
                                             bool((margin[inside] > 1e-10).all()))

    def test_underestimated_row_errors(self):
        rng = np.random.default_rng(2026)
        w = {k: rng.normal(size=x.shape) for k, x in constant(v=5).items()}
        params = sub.decompose(w)
        self.assertTrue(all(np.all(eps + 1e-9 >= actual) for _, eps, actual in params))
        with patch.object(sub, "row_bound", return_value=np.zeros(5)):
            with self.assertRaises(AssertionError):
                sub.decompose(w)
        sub.inputs(w)
        ordinary = sub.rowgap
        def omit_residual(x):
            return np.zeros(len(x)) if x is w["U"] else ordinary(x)
        with patch.object(sub, "rowgap", side_effect=omit_residual):
            with self.assertRaises(AssertionError):
                sub.inputs(w)

    def test_malformed_gap_must_not_hide_in_union(self):
        w = constant(target=1, length=2)
        mask = cubic.construct(w)
        check.check_groups(w, mask, [])
        a = np.zeros((100, 4, 4, 2), np.uint8)
        a[0, 1, 1, 1] = 1
        data = subcheck.validate(w, a, mask, np.array([]))
        # At m=1, gap=1 the only available token is 0. The original
        # count treats 0 as the number of choices, the inclusive count is 1.
        self.assertEqual(data["raw_count"][0], 0)
        self.assertEqual(data["inclusive_count"][0], 1)
        for wrong in (4, 255):
            a[1, 1, 1, 1] = wrong
            with self.assertRaises((AssertionError, ValueError)):
                subcheck.validate(w, a, mask, np.array([]))


def cached(ref, w, x, common):
    """Build independent cache inputs for the authors' gather-and-sum routine."""
    e, p, q, k, v, o, u = (torch.from_numpy(w[t]) for t in "EPQKVOU")
    vocab, d = e.shape
    length = len(p)
    scale = math.sqrt(d)
    z = e[None] + p[:, None]
    scores = ((z[-1] @ q) @ (z @ k).transpose(1, 2)) / scale
    shift = scores.transpose(1, 2)[..., None]
    h = (scores[:, None] - (shift[-1:] if common else shift)).exp()
    vout, pout, direct = e @ v @ o @ u, p @ v @ o @ u, z[-1] @ u
    read = (z @ v @ o @ u)[:, None, None] + direct[None, None, :, None]
    cache = dict(attn_exp=h, EVOU=vout, PVOU=pout, EUPU=direct, EPVOU_scaled=h[..., None]*read)
    cfg = types.SimpleNamespace(n_ctx=length, d_vocab=vocab)
    attn = types.SimpleNamespace(attn_scale=scale)
    model = types.SimpleNamespace(cfg=cfg, blocks=[types.SimpleNamespace(attn=attn)])
    return ref.run_model_cached(model, torch.as_tensor(x, dtype=torch.long), cache=cache).numpy()


class TestOfficialCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_default_dtype()
        cls.addClassCleanup(torch.set_default_dtype, old)
        torch.set_default_dtype(torch.float64)
        cls.ref = reference.literal_functions()

    def test_signed_correction_false_accept_and_quarantine(self):
        record = json.loads(Path("results/witness.json").read_bytes())
        w = reference.witness()
        self.assertEqual({k: x.tolist() for k, x in w.items()}, record["weights"])
        x = np.array(record["inputs"])
        scores = direct_logits(w, x)
        np.testing.assert_allclose(scores, record["logits"], rtol=0, atol=1e-12)
        self.assertEqual(int((scores.argmax(1) == x.max(1)).sum()), record["correct"])
        diff, total = reference.quad(self.ref, w, 1)
        self.assertEqual(total, record["claimed"])
        self.assertGreater(total, record["correct"])
        self.assertAlmostEqual(float(diff[0, 3, 1]), record["official_wrong_bound"])
        self.assertLess(float(diff[0, 3, 1]), 0)
        self.assertGreater(scores[12, 0] - scores[12, 3], 0)
        mask = cubic.construct(w)
        check.check_groups(w, mask, x[scores.argmax(1) != x.max(1)])
        a = np.zeros((100, 4, 4, 2), np.uint8)
        a[4] = (diff.numpy() < 0)
        checked = subcheck.validate(w, a, mask, np.array([]))
        self.assertEqual(checked["raw_count"][4], total)
        self.assertIn([0, 3, 1], checked["quarantined"])
        self.assertLessEqual(checked["inclusive_count"][4], record["correct"])

    def test_position_dependent_shift_changes_argmax(self):
        # One selectively attended token. Per-position subtraction deletes
        # the positional preference and replaces its mass by 1/4.
        w = dict(E=np.array([[1., 0.], [1., 1.]]), P=np.zeros((4, 2)),
                 Q=np.diag([1., 0.]), K=np.diag([1., 0.]), V=np.diag([0., 1.]),
                 O=np.eye(2), U=np.diag([.5, 1.]))
        w["P"][1, 0] = 10
        x = np.array([[0, 1, 0, 0]])
        original = cached(self.ref, w, x, False)
        direct = direct_logits(w, x)
        self.assertEqual(original.argmax(), 0)
        self.assertEqual(direct.argmax(), 1)
        np.testing.assert_allclose(cached(self.ref, w, x, True), direct, rtol=0, atol=1e-12)

    def test_shift_record_single_small_input(self):
        record = json.loads(Path("results/shift.json").read_bytes())
        _, w, _, _ = base.load_model("4-64", record["seed"])
        v = record["truncate_vocab"]
        w.update(E=w["E"][:v], U=w["U"][:, :v])
        x = np.array([record["x"]])
        direct = direct_logits(w, x)[0]
        wrong = cached(self.ref, w, x, False)[0]
        fixed = cached(self.ref, w, x, True)[0]
        for result, field in [(wrong, "original"), (fixed, "corrected"), (direct, "direct")]:
            np.testing.assert_allclose(result, record[field], rtol=0, atol=1e-11)
        self.assertAlmostEqual(float(abs(wrong - direct).max()), record["max_error"])
        np.testing.assert_allclose(fixed, direct, rtol=0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
