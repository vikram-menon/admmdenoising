"""Sanity checks independent of the actual E09 effects."""

import unittest

import numpy as np

from admmdenoising.studies.intermediate_training.stats import (
    FIELDS,
    balance,
    benefit,
    case_axis,
    comparisons,
    counts,
    draw_matrix,
    effect_pp,
    gain,
    interval,
    seed_row,
    summary_row,
)


class E09Analysis(unittest.TestCase):
    """Validate training comparisons and uncertainty using constructed scene blocks."""

    def test_balancing(self):
        """Reduce repeated inputs and budgets at the intended levels."""
        rng = np.random.default_rng(62026)
        x = rng.random((3, 60, 5))
        seeds, parents = balance(x)
        self.assertEqual(seeds.shape, (3, 10, 5))
        np.testing.assert_allclose(parents, x.reshape(3, 10, 6, 5).mean((0, 2)), atol=1e-15)
        np.testing.assert_allclose(seeds.mean(1), x.mean(1))
        with self.assertRaises(ValueError):
            balance(x[:, :59, :])

    def test_complete_groups(self):
        """Require complete observations for every paired training group."""
        dev = [
            dict(parent=f"p{p}", spp=n, repeat=r)
            for p in range(10)
            for n in (8, 32)
            for r in (1, 2, 3)
        ]
        self.assertEqual(len(case_axis(dev, "32")[0]), 30)
        with self.assertRaises(ValueError):
            case_axis(dev[:-1], "both")
        comps = comparisons()
        self.assertEqual(
            comps[0], ("conditioning", "raw-only-spatial/single", "raw-only-uniform/single")
        )
        self.assertEqual(sum(k == "pipeline" for k, _, _ in comps), 12)

    def test_draws_and_ratio_inside_each_draw(self):
        """Calculate percentage gain from the two means within each bootstrap draw."""
        a, b = np.arange(1.0, 11.0), np.arange(3.0, 13.0) ** 2
        ix = np.random.default_rng(74009).choice(10, size=(10000, 10), replace=True)
        mat = draw_matrix()
        np.testing.assert_allclose(mat.sum(1), 1.0)
        np.testing.assert_allclose(gain(mat @ a, mat @ b), 100 * (1 - a[ix].sum(1) / b[ix].sum(1)))
        # The nonlinear baseline makes the ratio of means measurably different from the mean of
        # individual percentage gains.
        self.assertGreater(np.abs(gain(mat @ a, mat @ b) - mat @ gain(a, b)).max(), 0.1)
        np.testing.assert_allclose(interval(mat @ a), np.percentile(a[ix].mean(1), [2.5, 97.5]))

    def test_interaction_sign_and_scale(self):
        """Check the sign and percentage-point scale of the loop interaction."""
        self.assertAlmostEqual(benefit(0.8, 0.6, 1.0, 0.5), 0.3)
        self.assertAlmostEqual(effect_pp(0.8, 0.6, 1.0, 0.5), 25.0)
        self.assertAlmostEqual(effect_pp(0.8, 0.6, 0.4, 0.3), 0.0)
        self.assertLess(benefit(0.8, 0.6, 0.4, 0.3), 0)
        self.assertAlmostEqual(benefit(0.8, 0.6, 0.8, 0.6), 0)

    def test_training_variability(self):
        """Measure variation across the three paired training fits."""
        self.assertEqual(counts([0, 1e-7, -1e-7, -1.0, 1.0, 2.0]), (1, 3, 2))
        row = seed_row({}, "demo", [-1.0, 2.0, 3.0], True)
        self.assertEqual((row["improved"], row["tied"], row["worse"]), (2, 0, 1))
        self.assertAlmostEqual(row["sample_sd"], np.sqrt(13 / 3))

    def test_seed_averaged_artifact_totals(self):
        """Average event counts across fits before summing over distinct observations."""
        x = np.ones((3, 60, len(FIELDS)))
        for j in range(3):
            x[j, :, FIELDS.index("new_pos")] = j
        y = summary_row("fake", "A", "both", "mean", x.mean(0), 10)
        self.assertEqual(y["new_pos"], 60)
        self.assertEqual(y["pixels"], 65536 * 60)
        self.assertEqual(y["q"], 1)
