"""Probe ray estimators and selection rules with controlled sample stacks."""

import unittest
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.core.weights import LUMA, sample_scores
from admmdenoising.studies.input_preprocessing.methods import (
    adaptive_gmon,
    attenuate,
    design,
    fixed_median,
    grid,
    luminance_statistics,
    neighborhood,
    pooled_score,
    preprocess,
    sample_clamp,
)
from admmdenoising.studies.input_preprocessing.select import balance, pick, select

CONFIG = read_json(Path("configs/protocols/input_preprocessing.json"))


class E04Tests(unittest.TestCase):
    """Test preprocessors under sample-count, tie and boundary cases."""

    def test_grid_and_coverage(self):
        """Require each configured method to cover its eligible sample counts."""
        for n, count, calls in [(8, 80, 202), (32, 83, 204)]:
            methods = list(design(CONFIG, n))
            self.assertEqual(len({m["method"] for m in methods}), count)
            self.assertEqual(sum(t["step"] for t in methods), calls)
            self.assertEqual(len([t for t in methods if t["e03_setting"]]), 12)
            self.assertEqual(
                sum(t["preprocessing"] == "fixed-8" for t in methods), 3 if n == 32 else 0
            )

    def test_constant_and_injected_sample(self):
        """Check constant inputs and the response to a single bright sample."""
        for n in (8, 32):
            x = np.full((n, 11, 11, 3), [0.125, 0.25, 0.5], np.float32)
            for inject in (False, True):
                if inject:
                    x[0, 3, 3] = 64
                    x[:, 7, 7] = 64
                y = x.mean(axis=0)
                lum, _, fire = luminance_statistics(x, 0.01)
                for spec in grid(CONFIG, n):
                    value = preprocess(CONFIG, spec, x, y, lum, fire)
                    if not inject:
                        np.testing.assert_array_equal(value, y)
                    else:
                        self.assertTrue((value[3, 3] < y[3, 3]).all(), spec)
                        if spec[1] == "median":
                            self.assertTrue((value[7, 7] < y[7, 7]).all())
                        else:
                            np.testing.assert_array_equal(value[7, 7], y[7, 7])

    def test_leave_one_out_color_ties_and_edges(self):
        """Check exclusion of the capped ray, color preservation and edge handling."""
        x = np.array([[1, 2, 3], [30, 12, 0], [0, 0, 0]], np.float32)[:, None, None]
        # Delete each ray explicitly to calculate its cap independently of the implementation's
        # sum-minus-ray shortcut.
        caps = np.array(
            [2 * max(float(np.delete(x @ LUMA, j, axis=0).mean()), 0.01) for j in range(3)]
        )
        expected = (
            sum(a * min(1, b / max(float((a @ LUMA).item()), 1e-12)) for a, b in zip(x, caps)) / 3
        )
        np.testing.assert_allclose(sample_clamp(x, 2, 0.01), expected, rtol=2e-7)
        # Controlled tie in luminance. The first vector is removed.
        np.testing.assert_allclose(
            attenuate(x, x.mean(0), np.array([2, 2, 1])[:, None, None], np.ones((1, 1)), 1),
            x[1:].mean(0),
        )
        y = np.ones((3, 3, 3), np.float32)
        y[0, :2] = 9
        np.testing.assert_allclose(neighborhood(y, 3, 2, 0.01)[0, 0], 9)
        y[0, 1] = 1
        np.testing.assert_allclose(neighborhood(y, 3, 2, 0.01)[0, 0], 2)

    def test_vector_median_seed_and_order(self):
        """Verify seeded group order and select whole RGB samples by luminance."""
        x = np.zeros((8, 1, 1, 3), np.float32)
        order = np.random.default_rng(12026).permutation(8)
        x[order, 0, 0] = np.repeat([[4, 0, 0], [0, 0, 1], [0, 2, 0], [0, 0, 3]], 2, axis=0)
        np.testing.assert_array_equal(fixed_median(x, 4, 12026)[0, 0], [2, 0, 1.5])
        with self.assertRaises(ValueError):
            fixed_median(x, 6, 12026)

    def test_adaptive_unequal_groups_and_independent_channels(self):
        # Cyclic means R=(0,1,2,3,24), G=(4,2,3,1,5), B=0.
        # Pairwise absolute differences over unordered pairs sum to 100,20,0.
        """Exercise channel-specific trimming even when group sizes differ."""
        x = np.array(
            [
                [0, 8, 0],
                [0, 4, 0],
                [1, 1, 0],
                [3, 1, 0],
                [24, 5, 0],
                [0, 0, 0],
                [2, 0, 0],
                [3, 5, 0],
            ],
            np.float32,
        )[:, None, None]
        value, gini, trim = adaptive_gmon(x, 5)
        np.testing.assert_allclose(gini[0, 0], [100 / 150, 20 / 75, 0])
        np.testing.assert_array_equal(trim[0, 0], [1, 0, 0])
        np.testing.assert_allclose(value[0, 0], [2, 3, 0])
        # Boundary G=0.5 must trim one mean from each side.
        v, g, t = adaptive_gmon(np.array([0.0, 0.0, 1.0, 1.0])[:, None], 4)
        np.testing.assert_array_equal([v[0], g[0], t[0]], [0.5, 0.5, 1])
        with self.assertRaises(ValueError):
            adaptive_gmon(x, 9)

    def test_exact_original_scores(self):
        """Require the shared sample scores to match the original implementation."""
        x = np.random.default_rng(74004).random((8, 6, 6, 3), dtype=np.float32)
        y = x.mean(axis=0)
        bundle = dict(normal=y, depth=y[..., 0], albedo=y)
        lum, mean, f = luminance_statistics(x, 0.01)
        pool, _ = pooled_score(bundle, lum, mean, 0.01)
        expected = sample_scores(x, **bundle, brightness_floor=0.01)
        np.testing.assert_array_equal(expected["pooled-relative"], pool)
        np.testing.assert_array_equal(expected["firefly"], f)

    def test_scene_balance_and_ties(self):
        """Balance scenes before applying the selection tie-break."""
        rows = [
            dict(parent_scene=s, spp=n, q=q)
            for s, n, q in [("a", 8, 0), ("a", 8, 0), ("a", 32, 1), ("b", 8, 1)]
        ]
        self.assertEqual(balance(rows, "q"), 0.75)
        choices = [
            dict(method=m, eligible=e, calls=k, total_s=z, q=q)
            for m, e, k, z, q in [
                ("a", False, 1, 1, 0),
                ("b", True, 2, 1, 0.25),
                ("c", True, 1, 4, 0.25000001),
                ("d", True, 1, 3, 0.25000003),
                ("e", True, 1, 3, 0.25000002),
            ]
        ]
        self.assertEqual(pick(choices, 1e-7), "d")
        with self.assertRaises(AssertionError):
            select([{"split": "legacy", "reference": "A"}], CONFIG)
