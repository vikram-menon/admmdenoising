"""Offline safeguards for E09. No allocations or real rendering."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from admmdenoising.studies.intermediate_training.data import CFG, digest, entries, load, maps
from admmdenoising.studies.intermediate_training.models import draws, identity
from admmdenoising.studies.intermediate_training.scores import score
from admmdenoising.studies.intermediate_training.worker import (
    ARMS,
    SEEDS,
    draw,
    sequence_hash,
    tree_hash,
)
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, forward


class TestE09(unittest.TestCase):
    """Validate training isolation and reproducibility before using model exports."""

    def test_guard_before_file_access(self):
        """Reject unapproved observations before opening the corpus."""
        with patch(
            "admmdenoising.studies.intermediate_training.data.verify", side_effect=AssertionError
        ):
            for split in ("audit-v2", "test-v2", "legacy"):
                with self.assertRaises(ValueError):
                    entries(split)
                with self.assertRaises(ValueError):
                    load({"split": split}, split)
            with self.assertRaises(ValueError):
                load({"split": "train-v2"}, "dev-v2")

    def test_every_draw_vs_independent_pcg(self):
        """Compare every scheduled minibatch against an independent PCG stream."""
        for s in SEEDS:
            self.assertEqual(digest(draws(s)), sequence_hash(s))
            self.assertTrue(all(len(row) == 2 for row in draw(s, 0)))
        self.assertEqual(len(set(map(sequence_hash, SEEDS))), 3)

    def test_optimizer_and_rng_hash(self):
        """Include optimizer and random generator state in checkpoint identity."""
        a = torch.arange(12).reshape(3, 4)
        b = a.T.contiguous().T
        self.assertEqual(tree_hash({"x": a, "v": 33}), tree_hash({"v": 33, "x": b}))
        self.assertNotEqual(tree_hash(a), tree_hash(a.float()))
        self.assertNotEqual(tree_hash({"opt": a + 1}), tree_hash({"opt": a}))

    def test_complete_roster(self):
        """Check all registered training and evaluation comparisons."""
        self.assertEqual(identity("raw-only-62028"), ("raw-only", 62028))
        with self.assertRaises(ValueError):
            identity("mixed-999")
        self.assertEqual(len(ARMS) * len(SEEDS) * 2 * 60 * 3, CFG["expected"]["predictions"])

    def test_fixed_map_historical(self):
        """Match the teacher's weight and conditioning maps to the historical rule."""
        s = np.random.default_rng(82).random((8, 11, 17, 3), dtype="f")
        frame = s[0]
        x = dict(samples=s, normal=np.zeros_like(frame), albedo=frame, depth=frame[..., 0])
        w, c = maps(x)
        m = Maps(x, need_pool=False)
        self.assertTrue(np.array_equal(w, m.weight("firefly", 1.0, 0.9)))
        self.assertTrue(np.array_equal(c, m.conditioning("spatial", 15)[0]))
        self.assertAlmostEqual(float(w.mean(dtype=float)), 1.0, places=6)

    def test_scalar_identity_with_nonlinear_denoiser(self):
        """Require the unit scalar loop to reproduce one nonlinear denoiser call."""
        x = np.random.default_rng(9).random((11, 12, 3), dtype="f")

        def fun(z):
            """Use a square root to expose changes that a linear identity filter could hide."""
            return np.sqrt(np.maximum(z, 0))

        y, f = forward(fun, x, None)
        # With unit weights the denoiser sees the original frame
        # at every step, even for a nonlinear response.
        ((_, z, history),) = continuation(x, y, f, np.ones(x.shape[:2], "f"), [8], fun)
        np.testing.assert_allclose(z, y, rtol=1e-6, atol=1e-6)
        self.assertEqual(len(history), 8)

    def test_reference_denominators(self):
        """Normalize predictions separately for each scoring reference."""
        a = np.random.default_rng(1).random((256, 256, 3))
        b = a * 0.5
        refs = {"mean": (a + b) / 2, "A": a, "B": b}
        rows, _ = score({"fake": a * 0.6}, a * 0.8, refs)
        np.testing.assert_allclose([r["q"] for r in rows], [3.0, 2.0, 1 / 3], rtol=1e-12)
        for r in rows:
            self.assertEqual(r["raw_pos"] + r["eligible_new_pos"], 65536)
            self.assertEqual(r["raw_neg"] + r["eligible_new_neg"], 65536)
            self.assertEqual(r["output_pos"], r["persistent_pos"] + r["new_pos"])
