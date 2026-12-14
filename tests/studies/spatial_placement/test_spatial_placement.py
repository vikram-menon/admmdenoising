"""Check the transfer boundary separately from the numerical behavior of penalty maps."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from admmdenoising.core.weights import LUMA, _scaled_score, penalty_map
from admmdenoising.studies.pooled_variance.maps import Maps, flat_pool
from admmdenoising.studies.sample_statistics.engine import continuation
from admmdenoising.studies.sample_statistics.maps import rank_match
from admmdenoising.studies.spatial_placement import design as d
from admmdenoising.studies.spatial_placement.maps import (
    Observation,
    arrange,
    condition,
    flat_score,
    image_scores,
    image_weights,
)


class Boundary(unittest.TestCase):
    """Exercise restrictions on post-development comparisons."""

    def test_early(self):
        """Deny transfer before a lock exists."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(d, "LOCK", Path(tmp) / "no.json"):
            with self.assertRaises(ValueError):
                d.gate(record=True)

    def test_tamper(self):
        """Detect a changed lock even when the original digest file remains."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy.json"
            path.write_text("a")
            path.with_suffix(".sha256").write_text(d.sha256(path))
            path.write_text("b")
            with patch.object(d, "LOCK", path), self.assertRaises(ValueError):
                d.gate(record=True)

    def test_unlisted_job(self):
        """Reject an extra map variant or reordered comparison list."""
        roles = deepcopy(d.ROLES[d.TEST])
        self.assertEqual(len(d.check_roles(roles, d.XFER)), 9)
        roles["spatial"][2] = "shuffle-12027"
        with self.assertRaises(ValueError):
            d.check_roles(roles, d.XFER)
        with self.assertRaises(ValueError):
            d.check_roles(d.ROLES[d.TEST], d.XFER[::-1])

    def test_balanced(self):
        """Require every registered comparison to have all necessary map variants."""
        for split, arms in [(d.DEV, [26, 10]), (d.TEST, [5, 4])]:
            self.assertEqual([len(set(d.ROLES[split][g])) for g in d.GROUPS], arms)
            self.assertTrue(all(c in d.comparisons(split) for c in d.XFER))
            for g, a, b in d.comparisons(split):
                for k in (a, b):
                    self.assertTrue(set(d.REPS.get(k, [k])).issubset(d.ROLES[split][g]))


class MapRules(unittest.TestCase):
    """Check map dependencies using a small rectangular observation."""

    def setUp(self):
        """Build a reproducible ray stack and initially uniform surface guides."""
        rng = np.random.default_rng(26)
        s = rng.random((8, 19, 23, 3), dtype="f")
        self.y = s.mean(0)
        self.o = self.y * 0.8
        self.bundle = dict(
            beauty=self.y,
            samples=s,
            normal=self.y * 0,
            albedo=self.y * 0,
            depth=np.ones(self.y.shape[:2]),
        )

    def test_constant(self):
        """Keep the penalty centered when the score carries no spatial variation."""
        y = np.zeros_like(self.y)
        for v in image_weights(y, y).values():
            self.assertTrue(np.all(v == 0.5))
        s = self.bundle["samples"] * 0 + 1
        self.assertTrue(np.all(flat_score(s) == 0))
        self.assertTrue(np.all(image_scores(y, y + 1)["gradient"] == 0))
        np.testing.assert_allclose(image_scores(y, y + 1)["R"], 100, rtol=1e-7)

    def test_edges(self):
        """Verify local image features at frame boundaries."""
        y = self.y
        L = y.astype(float) @ LUMA
        p = np.pad(L, 2, mode="edge")
        neighborhood = np.lib.stride_tricks.sliding_window_view(p, (5, 5))
        scores = image_scores(y, self.o)
        np.testing.assert_allclose(flat_pool(L), neighborhood.mean((2, 3)), atol=1e-14)
        np.testing.assert_allclose(scores["variance"], neighborhood.var((2, 3)), atol=1e-14)
        dy, dx = np.gradient(L)
        dx[:, [0, -1]] /= 2
        dy[[0, -1], :] /= 2
        np.testing.assert_allclose(scores["gradient"], np.hypot(dx, dy))

    def test_rgb_invariance(self):
        """Ensure RGB-only weights ignore changes to rays and surface guides."""
        original = image_weights(self.y, self.o)
        b = self.bundle
        # Change every non-RGB input while leaving the two images untouched. Any resulting
        # difference would expose a hidden dependency.
        for k in ("samples", "normal", "depth", "albedo"):
            b[k][:] = 7
        other = Observation(b, d.BLOCKS["B"])
        for k, w, _ in other.weights(d.IMAGE, self.o):
            np.testing.assert_array_equal(original[k], w)
        np.testing.assert_array_equal(image_weights(self.y, self.o, True)["R"], original["R"])
        self.assertEqual(condition(other.m, "uniform")[0], 15 / 255)

    def test_guides_and_flat(self):
        """Allow guides to affect pooled variance while leaving flat pooling unchanged."""
        a = Maps(self.bundle)
        b = Maps(dict(self.bundle, albedo=self.y, normal=self.o))
        np.testing.assert_array_equal(a.flat, b.flat)
        np.testing.assert_array_equal(a.flat, _scaled_score(flat_score(self.bundle["samples"])))
        self.assertFalse(np.array_equal(a.pooled, b.pooled))

    def test_determinism(self):
        """Reproduce every placement and preserve the exact donor values."""
        a = Maps(self.bundle)
        p = a.weight("pooled", 0.5, 0.9)
        for name in d.PLACED:
            w = arrange(a, p, name)
            np.testing.assert_array_equal(w, arrange(a, p, name))
            np.testing.assert_array_equal(np.sort(w, axis=None), np.sort(p, axis=None))
            if name == "flip":
                self.assertTrue(w.flags.c_contiguous)
        np.testing.assert_array_equal(arrange(a, p, "shift-64-64"), np.roll(p, (64, 64), (0, 1)))

    def test_ties(self):
        """Resolve equal scores with the seeded ordering and keep constant weights flat."""
        donor = np.arange(120, dtype="f").reshape(10, 12)
        scores = donor * 0
        expected = np.random.default_rng(12026).permutation(donor.size)
        w = rank_match(donor, scores, reverse=False, seed=12026)
        np.testing.assert_array_equal(w.ravel()[expected], donor.ravel())
        self.assertTrue(np.all(penalty_map(_scaled_score(scores), 0.5, 0.9) == 0.5))

    def test_continuation(self):
        """Reuse the saved first prediction and count only subsequent denoiser calls."""
        saved = self.o.copy()
        calls = []

        def net(x):
            """Record each continuation input and apply the known scaling used by the fixture."""
            calls.append(x.copy())
            return 0.8 * x

        w = np.full(self.y.shape[:2], 0.5, "f")
        ((_, _, tr),) = continuation(self.y, self.o, dict(denoiser_seconds=0.0), w, [8], net)
        self.assertEqual((len(calls), len(tr)), (7, 8))
        u = self.y - self.o
        np.testing.assert_array_equal(calls[0], (self.y + 0.5 * (self.o - u)) / 1.5 + u)
        np.testing.assert_array_equal(self.o, saved)
