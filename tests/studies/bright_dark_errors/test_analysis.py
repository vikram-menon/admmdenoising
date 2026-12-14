"""Reconstruct the expected grouping and resampling of synthetic error scores."""

import unittest

import numpy as np

from admmdenoising.studies.bright_dark_errors.figures import select
from admmdenoising.studies.bright_dark_errors.report import boot, groups, intervals, stats


class ReductionTests(unittest.TestCase):
    """Check that score reductions keep comparison arms paired by scene."""

    def test_order_and_blocks(self):
        """Recover complete budget and repeat blocks after shuffling the input cases."""
        cases = [
            dict(parent=str(k), family=str(k // 2), spp=s, repeat=r)
            for k in range(20)
            for s in (8, 32)
            for r in (1, 2, 3)
        ]
        np.random.default_rng(1).shuffle(cases)
        blocks = list(groups(cases))
        self.assertEqual(len(blocks), 93)
        for scope, _, spp, idx, labels in blocks:
            self.assertEqual(
                idx.shape, ({"all": 20, "family": 2, "parent": 1}[scope], 1 if spp else 2, 3)
            )
            for p, group in zip(labels, idx):
                self.assertEqual(
                    [(cases[i]["parent"], cases[i]["spp"], cases[i]["repeat"]) for i in group.flat],
                    [(p, s, r) for s in ([spp] if spp else [8, 32]) for r in [1, 2, 3]],
                )

    def test_equal_scene_bootstrap(self):
        """Compare weighted intervals with explicit scene draws, including zero baselines."""
        a = np.arange(1, 21, dtype=float)
        b = a[::-1] + 2
        ix = np.random.default_rng(74005).integers(20, size=(10000, 20))
        # Use identical draws for both arms and form the ratio after averaging each draw.
        left, right = a[ix].mean(1), b[ix].mean(1)
        expected = np.concatenate(
            [np.quantile(v, [0.025, 0.975]) for v in (left - right, 100 * (1 - left / right))]
        )
        np.testing.assert_allclose(intervals(boot(20), a, b), expected)
        result = intervals(boot(20), np.stack([a, a], 1), np.stack([b, b * 0], 1))
        np.testing.assert_allclose(result[:, 0], expected)
        self.assertTrue(np.isnan(result[2:, 1]).all())

    def test_direction_and_tolerance(self):
        """Reverse the preferred direction for SSIM while keeping numerical ties neutral."""
        a, b = np.array([1, 2, 3.00000001, 4.0]), np.array([2, 1, 3.0, 3.0])
        for metric, w, l in [("q", 1, 2), ("ssim", 2, 1)]:
            res = stats(metric, a, b, list("abcd"))
            self.assertEqual((res["wins"], res["ties"], res["losses"]), (w, 1, l))
        self.assertIsNone(stats("dim_bias", a, b, list("abcd"))["gain_pct"])

    def test_ranked_examples(self):
        """Break equal example scores by scene ID and use the lower median."""
        rows = [
            dict(group=f"s{i:02d}", q=0, candidate="frozen/firefly", baseline="frozen/scalar")
            for i in reversed(range(20))
        ]
        chosen = select("frozen", "firefly", rows)
        self.assertEqual([x[1] for x in chosen], ["s00", "s09", "s19"])
