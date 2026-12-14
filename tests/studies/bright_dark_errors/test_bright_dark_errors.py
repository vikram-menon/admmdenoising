"""Check error states and display metrics against small, independently computed examples."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from admmdenoising.studies.bright_dark_errors.archive import guard, load, registry
from admmdenoising.studies.bright_dark_errors.metrics import (
    DisplayReference,
    Reference,
    classify,
    crop_box,
    display_rgb,
    transitions,
)


class ArtifactTests(unittest.TestCase):
    """Exercise the audit boundaries, pixel classifications and example selection."""

    def test_reject_before_io(self):
        """Reject invalid audit case identifiers before attempting any file reads."""
        for split in ("test-v2", "train-v2", "dev-v2", "legacy"):
            with patch("admmdenoising.studies.bright_dark_errors.archive.read_inputs") as loader:
                with self.assertRaises(ValueError):
                    load(dict(split=split), {})
                loader.assert_not_called()
        with self.assertRaises(ValueError):
            guard(dict(split="audit-v2", parent="../other", spp=8, repeat=1))

    def test_all_states_and_denominators(self):
        """Account for all nine raw-to-output transitions and their eligible populations."""
        y = np.array([-0.09, -0.02, 0.09])
        # Transposing the three repeated rows pairs every possible
        # starting state with every ending state exactly once.
        a = np.tile(y[:, None], (1, 3))
        b = a.T
        self.assertEqual(classify(np.array([-0.02, 0.02]), 0.02).tolist(), [1, 1])
        t = transitions(classify(a, 0.02), classify(b, 0.02), b, 0.02)
        self.assertEqual(
            sum(t[k] for k in t if "_to_" in k and not k.endswith(("_mp", "_rate"))), 9
        )
        self.assertEqual(t["overcorrected_neg"], 1)
        self.assertEqual(t["corrected_pos"], 1)
        self.assertEqual(t["new_pos"], 2)
        self.assertEqual(t["eligible_new_neg"], 6)
        self.assertAlmostEqual(t["new_neg_rate"], 2 / 6)
        self.assertAlmostEqual(t["neg_to_ok_per_mp"], 1e6 / 9)
        self.assertAlmostEqual(t["pos_to_neg_rate"], 1 / 3)
        self.assertAlmostEqual(t["excess_pos"], 0.21)
        self.assertAlmostEqual(t["new_excess_neg"], 0.14)

    def test_empty_denominator_and_percentile_ties(self):
        """Keep ratios undefined without support and handle equal percentile cutoffs."""
        raw = np.zeros((11, 12, 3))
        t, r = Reference(raw, raw).score(raw)
        self.assertIsNone(t["persistent_pos_rate"])
        self.assertIsNone(r["q"])
        self.assertTrue(r["zero_denominator"])
        self.assertEqual((r["dim_n"], r["highlight_n"]), (132, 132))
        self.assertFalse(r["highlight_empty"])
        ev = Reference(raw, np.ones_like(raw))
        self.assertIsNone(ev.score(raw)[1]["lost_rate"])
        self.assertIsNone(ev.score(raw)[0]["new_neg_rate"])

    def test_highlight_loss_is_conditional(self):
        """Count lost highlights only among initially acceptable bright pixels."""
        target = np.full((20, 20, 3), 0.03)
        target[:1, :5] = 3
        raw = target.copy()
        raw[0, 1] = 6
        raw[0, 2] = 0
        p = raw.copy()
        p[0, :4] = 0
        t, r = Reference(raw, target).score(p)
        self.assertEqual(
            (r["highlight_n"], r["eligible_highlights"], r["lost_highlights"]), (5, 3, 2)
        )
        self.assertAlmostEqual(r["highlight_mae"], 2.4, places=6)
        self.assertEqual(t["new_neg"], 3)
        self.assertEqual(t["overcorrected_pos"], 1)
        self.assertEqual(t["persistent_neg"], 1)

    def test_reference_rebuild_and_units(self):
        """Recompute target-dependent quantities and check their reporting units."""
        a = np.arange(300).reshape(10, 10, 3).astype(float) / 20
        b = a[::-1].copy()
        self.assertFalse(np.array_equal(Reference(b, a).dim, Reference(b, b).dim))
        tr, r = Reference(a, b).score(a)
        self.assertEqual(r["q"], 1.0)
        self.assertEqual(tr["new_pos"] + tr["new_neg"], 0)
        with self.assertRaises(ValueError):
            Reference(a, b).score(a[:5])
        with self.assertRaises(ValueError):
            Reference(a, b).score(np.full_like(a, np.nan))

    def test_display_and_gaussian_ssim(self):
        """Compare display metrics with independent PSNR and Gaussian SSIM calculations."""
        rng = np.random.default_rng(740)
        x, y = rng.uniform(-0.2, 4, (2, 45, 53, 3))
        a, b = display_rgb(x), display_rgb(y)
        self.assertTrue(0 <= a.min() <= a.max() < 1)
        np.testing.assert_allclose(
            display_rgb([[[-1, 1, 0.001]]]), [[[0, 0.7353569830524495, 12.92 * 0.001 / 1.001]]]
        )
        d = DisplayReference(y).score(x)
        expected = structural_similarity(
            b,
            a,
            win_size=11,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            data_range=1,
            use_sample_covariance=False,
        )
        self.assertAlmostEqual(d["ssim"], expected, places=12)
        self.assertAlmostEqual(d["psnr_db"], peak_signal_noise_ratio(b, a, data_range=1), places=12)
        self.assertAlmostEqual(DisplayReference(x).score(x)["ssim"], 1)
        self.assertTrue(np.isinf(DisplayReference(x).score(x)["psnr_db"]))

    def test_average_ranks_and_constants(self):
        """Average tied ranks and leave correlations with constant fields undefined."""
        score = np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
        err = np.array([[2.0, 2.0, 2.0], [0.0, 1.0, 5.0]])
        raw = np.repeat(err[:, :, None], 3, axis=-1)
        ev = Reference(raw, raw * 0)
        self.assertAlmostEqual(
            ev.correlation(score)["spearman"], spearmanr(score.ravel(), err.ravel()).statistic
        )
        self.assertIsNone(ev.correlation(score * 0)["spearman"])
        self.assertTrue(Reference(raw, raw).correlation(score)["constant_error"])

    def test_signed_crop_change_and_tie(self):
        """Keep the sign of the selected change and prefer the first tied pixel."""
        image = np.zeros((80, 80, 3))
        base = image.copy()
        base[2, 79] = base[70, 0] = 3
        x, y, x0, y0, delta = crop_box(base, image, image)
        self.assertEqual((x, y, x0, y0), (79, 2, 16, 0))
        self.assertLess(delta, 0)

    def test_no_independent_or_historical_choices(self):
        """Require the original matched settings for all 33 archived methods."""
        methods = registry()
        self.assertEqual(len({m["arm"] for m in methods}), 33)
        self.assertEqual([m["rho"] for m in methods if m["arm"] == "1k-spatial/pooled"], [0.125])
        self.assertEqual([m["sigma_255"] for m in methods if m["arm"] == "frozen/single"], [10])
        self.assertEqual([m["rho"] for m in methods if m["arm"] == "oidn-rgb/firefly"], [0.75])
