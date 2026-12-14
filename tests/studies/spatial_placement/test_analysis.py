"""Verify scene reductions and reproducible example choices for the placement study."""

from unittest import TestCase

import numpy as np

from admmdenoising.studies.spatial_placement.design import DEV, REPS, SEEDS, TEST, comparisons
from admmdenoising.studies.spatial_placement.figures import choose
from admmdenoising.studies.spatial_placement.replay import replica
from admmdenoising.studies.spatial_placement.stats import (
    METRICS,
    aggregate,
    boot,
    counts,
    differences,
    direction,
    interval,
    ratio,
    summary_values,
)


class Analysis(TestCase):
    """Exercise paired effects and ranking on fabricated observations."""

    def test_count_distinct_images(self):
        """Average fitted predictions' counts before accumulating distinct frames."""
        # The axes are scene, sample budget, render repeat, fit and metric. Vary one fit so
        # counting it as an extra image changes the expected total.
        data = np.ones((10, 2, 3, 3, len(METRICS)))
        data[:, :, :, 1, :] *= 4
        _, p = aggregate(data)
        stats = summary_values(p)
        self.assertEqual(stats["q"], 2)
        self.assertEqual(stats["new_pos"], 120)
        self.assertEqual(stats["pixels"], 120)
        self.assertEqual(stats["lost_highlights_rate"], 1)
        self.assertEqual(stats["output_neg_per_mp"], 1e6)

    def test_bootstrap(self):
        """Compare gain and difference intervals with explicit matched scene draws."""
        for n in (10, 20):
            ids = list(map(str, range(n)))
            weights = boot(ids)
            a, b = np.arange(1, n + 1) / n, np.arange(2, n + 2) ** 2 / n
            indices = np.random.default_rng(74012).integers(n, size=(10000, n))
            r = {}
            differences(r, "q", a, b, a - b, ids, weights)
            x, y = a[indices].mean(1), b[indices].mean(1)
            np.testing.assert_allclose(
                [r["q_gain_lo"], r["q_gain_hi"]], np.percentile(100 * (1 - x / y), [2.5, 97.5])
            )
            np.testing.assert_allclose([r["q_delta_lo"], r["q_delta_hi"]], interval(x - y))
            self.assertEqual(r["q_wins"], n)

    def test_undefined(self):
        """Leave zero-baseline gains undefined and count the affected bootstrap samples."""
        self.assertIsNone(ratio(1, 0))
        row = {}
        differences(row, "e", np.ones(2), np.zeros(2), np.ones(2), ["a", "b"], boot(["a", "b"]))
        self.assertIsNone(row["e_gain_lo"])
        self.assertEqual(row["e_undefined_ratios"], 10000)
        self.assertEqual(counts(np.array([1e-7, -1e-7, 2e-7, -2e-7])), (1, 2, 1))

    def test_order(self):
        """Preserve the transfer comparison order and replica membership."""
        for k, v in REPS.items():
            self.assertEqual(v, replica(k))
        self.assertEqual(comparisons(TEST)[0], ["spatial", "P", "shift-64-64"])
        self.assertAllUnique(comparisons(DEV))
        self.assertAllUnique(comparisons(TEST))

    def assertAllUnique(self, rows):
        """Reject duplicate ordered contrast definitions."""
        self.assertEqual(len(rows), len(set(map(tuple, rows))))

    def test_case_selection(self):
        """Resolve ties among scenes, fitted networks and shifted controls deterministically."""
        rows = {}
        for case in ["c", "b", "a", "d"]:
            for seed in SEEDS:
                rows[case, seed, "spatial", "P"] = {"q": 1}
                for k in REPS["shift"]:
                    rows[case, seed, "spatial", k] = {"q": 0.7}
        out = choose(rows, "spatial", "P", "shift")
        self.assertEqual([r["case"] for r in out], ["a", "b", "d"])
        self.assertTrue(
            all(r["realization"] == "shift-0-64" and r["training_seed"] == 62026 for r in out)
        )
        self.assertAlmostEqual(out[0]["case_delta"], 0.3)

    def test_ties(self):
        """Treat differences at the tolerance boundary as ties."""
        self.assertEqual(direction(-1e-7), "tie")
        self.assertEqual(direction(1.1e-7), "loss")
        self.assertEqual(direction(-1.1e-7), "win")
