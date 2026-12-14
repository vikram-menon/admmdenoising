"""Use isolated bright rays and material boundaries to test spatial weighting."""

import unittest

import numpy as np

from admmdenoising.core.metrics import HDRMetrics
from admmdenoising.core.weights import confidence_blend, penalty_map, sample_scores, shuffle_map


class WeightMapTests(unittest.TestCase):
    """Exercise how low-sample statistics become bounded penalties."""

    def setUp(self):
        """Put a single bright ray at the center of an otherwise uniform surface."""
        self.samples = np.full((8, 7, 7, 3), 0.02, dtype=np.float32)
        self.samples[0, 3, 3] = 1
        self.normal = np.zeros((7, 7, 3), np.float32)
        # Start with uniform guides so each test can introduce one surface boundary at a time.
        self.depth = np.ones((7, 7), np.float32)
        self.albedo = np.ones_like(self.normal)

    def test_isolated_bright_sample_and_geometry_guided_pooling(self):
        """Allow pooled variance to spread across the surface but stop at an albedo edge."""
        self.albedo[:, 4:] = 0
        scores = sample_scores(self.samples, self.normal, self.depth, self.albedo, 0.01)
        self.assertGreater(scores["variance"][3, 3], scores["variance"][3, 2])
        self.assertGreater(scores["firefly"][3, 3], scores["firefly"][3, 2])
        self.assertGreater(scores["pooled-relative"][3, 2], 0)
        self.assertEqual(scores["pooled-relative"][3, 4], 0)
        np.testing.assert_array_equal(
            scores["variance-firefly"], (scores["variance"] + scores["firefly"]) / 2
        )

    def test_bounds_mean_shuffle_and_blend(self):
        """Check centering, bounds, histogram preservation and the single-blend formula."""
        score = np.arange(49, dtype=np.float64).reshape(7, 7) / 48
        diagonal = penalty_map(score, 0.75, 0.9)
        self.assertAlmostEqual(float(diagonal.mean()), 0.75)
        self.assertGreater(float(diagonal.min()), 0.075)
        self.assertLess(float(diagonal.max()), 1.425)
        shuffled = shuffle_map(diagonal, 12)
        np.testing.assert_array_equal(np.sort(diagonal.ravel()), np.sort(shuffled.ravel()))
        self.assertFalse(np.array_equal(diagonal, shuffled))
        y = self.samples.mean(0)
        expected = (y + diagonal[..., None] * (2 * y)) / (1 + diagonal[..., None])
        np.testing.assert_allclose(confidence_blend(y, 2 * y, diagonal), expected, rtol=2e-7)

    def test_dim_mask_retains_zero_variance_misses(self):
        """Keep pixels that missed all light in the dim, low-variance evaluation region."""
        config = dict(
            dim_quantile=0.25,
            highlight_quantile=0.99,
            low_variance_quantile=0.25,
            outlier_relative_threshold=0.5,
            outlier_absolute_threshold=0.02,
        )
        ref = np.full((7, 7, 3), 0.2, np.float32)
        ref[:2] = 0.03
        metrics = HDRMetrics(ref, self.samples, config)
        report = metrics.measure(self.samples.mean(axis=0))
        self.assertTrue(metrics.dim_low_variance[:2].all())
        self.assertAlmostEqual(report["dim_low_variance_bias"], -0.01)
        self.assertEqual(report["bright_outliers"], 0)
