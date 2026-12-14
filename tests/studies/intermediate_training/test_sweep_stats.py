"""Synthetic balance, folds and sign conventions independent of measured supplement effects."""

import inspect
import unittest

import numpy as np

from admmdenoising.studies.intermediate_training.sweep_cpu import infer
from admmdenoising.studies.intermediate_training.sweep_design import CENTERS, PLAN
from admmdenoising.studies.intermediate_training.sweep_grid import FIELDS, Grid, roster, scale
from admmdenoising.studies.intermediate_training.sweep_replay import value
from admmdenoising.studies.intermediate_training.sweep_stats import (
    boot,
    effects,
    flags,
    mean_spp,
    metrics,
    tradeoffs,
)
from admmdenoising.studies.pooled_variance.maps import Maps


class SupplementTests(unittest.TestCase):
    """Exercise the development grid independently of the original numerical results."""

    def test_reference_free(self):
        """Keep scoring references out of the CPU inference interface."""
        self.assertEqual(
            list(inspect.signature(infer).parameters), ["y", "nets", "firsts", "maps", "shuffled"]
        )

    def test_folds_and_nested_exclusion(self):
        """Exclude both the outer omission and the current withheld scene before fitting."""
        g = Grid.__new__(Grid)
        g.parents = list("abcdefghij")
        g.centers = [0.125, 0.5, 0.75]
        q = np.ones((3, 3, 10))
        q[0] = 0.5
        q[1] = 0.8
        q[0, :, 2] = 10
        costs = np.ones_like(q)
        g.inputs = {("MS", "S"): (q, costs), ("MS", "F"): (q[::-1], costs)}
        fit, rows = g.fit()
        self.assertEqual(fit["MS", "S", -1], 0.5)
        self.assertEqual(fit["MS", "S", 2], 0.125)
        self.assertEqual(fit["MS", "F", 2], 0.75)
        for x in rows:
            self.assertNotIn(x["held"], x["training_parents"].split("|"))
        selection = {c.name: c for c in roster(g.centers, False)}
        for pol, want in [("held-optimized", "MS/F@0.75"), ("held-matched", "MS/F@0.125")]:
            s = g.schedule(selection[pol + "/MS/F-S"], fit, list(range(10)))
            self.assertEqual(s[0][2], "MS/S@0.125")
            self.assertEqual(s[1][2], want)
        q[:, :, 2] = np.nan
        q[:, 0] = np.nan
        alt, rest = g.fit("c", [1, 2], [j for j in range(10) if j != 2])
        self.assertNotIn(("MS", "S", 2), alt)
        self.assertEqual(alt["MS", "S", 6], 0.125)
        for row in rest:
            self.assertNotIn("c", row["training_parents"])
            self.assertNotIn("62026", row["training_seeds"])

    def test_ratio_of_means_and_interaction(self):
        """Compute gain from group means and compare the two loop benefits."""
        v = np.array([[0.8, 0.08], [0.6, 0.06], [1.0, 0.4], [0.5, 0.1]])
        np.testing.assert_allclose(effects(v), [0.3, 0.28, 25.0, 50.0])
        np.testing.assert_allclose(effects(v), value(v))
        x = np.random.default_rng(471).uniform(0.2, 1, (4, 10, 2))
        index = np.random.default_rng(74009).choice(10, (10000, 10), replace=True)
        expected = value(x.transpose(1, 0, 2)[index].mean(1))
        np.testing.assert_allclose(boot(x), np.quantile(expected, [0.025, 0.975], axis=0))

    def test_balance_and_counts(self):
        """Preserve equal scene weights and count distinct observations."""
        x = np.ones((3, 10, 2, 3, len(FIELDS)))
        x[:, :, 1] *= 3
        for i in range(3):
            x[i, ..., FIELDS.index("new_pos")] = i
        x[..., FIELDS.index("eligible_new_pos")] = 5
        # The three fits predict the same 60 observations. Their mean count is one event per frame,
        # giving a total of 60.
        y = x.mean(0)
        z = metrics(mean_spp(y, "both").mean(0) * scale(60))
        self.assertEqual(z["q"], 2)
        self.assertEqual(z["new_pos"], 60)
        self.assertEqual(z["new_pos_rate"], 0.2)
        self.assertEqual(mean_spp(y, "32")[0, 0], 3)

    def test_no_unit_in_optimization(self):
        """Keep the unit-penalty historical control outside the optimization grid."""
        self.assertEqual(CENTERS, [0.125, 0.75, 0.5])
        self.assertEqual(len(roster(CENTERS, False)), 380)
        self.assertEqual(len(roster(CENTERS, True)), 383)
        self.assertEqual(sum(c.held for c in roster(CENTERS, False)), 80)
        self.assertFalse(any("oldP" in str(c.terms) for c in roster(CENTERS, True)))

    def test_shuffling_holds_c_and_histogram(self):
        """Move penalties without changing their histogram or the denoiser noise field."""
        rng = np.random.default_rng(10)
        samples = rng.random((8, 16, 24, 3), dtype=np.float32)
        maps = Maps({"samples": samples}, need_pool=False)
        c = maps.conditioning("spatial", 15)[0].copy()
        w = maps.weight("firefly", 0.125, 0.9)
        for seed in PLAN["shuffle_seeds"]:
            z = maps.weight("fire-shuffled", 0.125, 0.9, seed)
            np.testing.assert_array_equal(np.sort(w, None), np.sort(z, None))
            np.testing.assert_array_equal(c, maps.conditioning("spatial", 15)[0])
            self.assertFalse(np.array_equal(z, w))

    def test_artifact_oppositions(self):
        """Flag artifact changes that oppose an apparent error improvement."""
        v = np.ones((2, len(FIELDS)))
        for k in ("q", "persistent_pos", "psnr_db"):
            v[1, FIELDS.index(k)] = 0.75
        for k in ("rgb_rmse", "dim_rmse", "lost_highlights", "new_pos"):
            v[1, FIELDS.index(k)] = 1.2
        res = flags(v)
        for flag in (
            "q_better_rgb_worse",
            "q_better_dim_worse",
            "persistent_down_new_up",
            "suppressed_lost_more",
            "display_vs_q",
        ):
            self.assertTrue(res[flag])
