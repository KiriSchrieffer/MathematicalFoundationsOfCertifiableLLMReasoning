"""Check the independent trainer's tiny deterministic run and FP64 baseline."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import train
from verification.brute import direct_logits


class TrainTests(unittest.TestCase):
    def test_data_initialization_and_log1p(self):
        self.assertEqual(list(train.SHAPES), list("EPQOKVU"))
        self.assertEqual(train.reseed(123, "model"), 613947648)
        self.assertEqual(train.reseed(train.reseed(123, "dataset_seed"), "train"), 3402695680)
        w = train.initialize(100)
        x = train.draw(101, 32)
        out = train.logits(w, x)
        expected = direct_logits({k: a.detach().numpy() for k, a in w.items()}, x.numpy())
        np.testing.assert_allclose(out.detach().numpy(), expected, rtol=1e-5, atol=1e-6)
        for scores in (out.double(), torch.zeros_like(out, dtype=torch.float64, requires_grad=True)):
            loss = train.loss_fn(scores, x.amax(1))
            ref = torch.nn.functional.cross_entropy(scores, x.amax(1))
            torch.testing.assert_close(loss, ref, atol=1e-12, rtol=0)
            grad = torch.autograd.grad(loss, scores)[0]
            grad_ref = torch.autograd.grad(ref, scores)[0]
            torch.testing.assert_close(grad, grad_ref, atol=1e-12, rtol=0)

    def test_short_training_replay(self):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with patch.object(train, "STEPS", 2), patch.object(train, "BATCH", 32):
                first, archive, log = train.train_one(999)
                second, replay, history = train.train_one(999)
                self.assertEqual(archive, replay)
                self.assertEqual(log, history)
                self.assertEqual(first["train"], second["train"])
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
