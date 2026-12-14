"""Exercise volume-region boundaries and transitions using constructed pixel states."""

import unittest

import numpy as np

from admmdenoising.studies.bright_dark_errors.metrics import Reference, classify
from admmdenoising.studies.fog_and_smoke.metrics import (
    ARMS,
    PARTITIONS,
    diagnostics,
    extrema,
    matrix,
    pair_transition,
    partitions,
    region_rates,
    region_totals,
    shares,
)
from admmdenoising.studies.fog_and_smoke.source import C, indexed

CFG = C["diagnostics"]


class Diagnostics(unittest.TestCase):
    """Check masks, excess errors, attribution and crop extrema."""

    def test_signed_thresholds(self):
        """Treat equality at either signed cutoff as within tolerance."""
        for cut in (0.02, 0.5):
            e = np.array([-cut - 1e-10, -cut, cut, cut + 1e-10])
            self.assertEqual(classify(e, cut).tolist(), [0, 1, 1, 2])

    def test_black_lit_and_exact_bins(self):
        """Test exact bin boundaries and distinguish missed light from a black target."""
        raw = np.zeros((20, 20, 3))
        raw[0, 1, 1] = 0.001
        ref = Reference(raw, np.full_like(raw, 0.3))
        ref.y[0, 0] = 0.02
        score = np.resize([0.249, 0.25, 0.749, 0.75, 1], ref.y.shape)
        rse = np.resize([0.499, 0.5, 0.999, 1, 1.01], ref.y.shape)
        m, _ = partitions(ref, score, rse, CFG)
        for key in ("firefly", "rse"):
            self.assertEqual(m[key][0, :5].tolist(), [0, 1, 1, 2, 2])
        self.assertEqual(m["missed_light"][0, :3].tolist(), [False, False, True])
        self.assertEqual(m["frame"].sum(), 400 - 16)
        self.assertTrue(m["frame"][7, 9])
        self.assertFalse(m["frame"][8, 9])

    def test_gradient_ties_and_replicated_border(self):
        """Include tied interior gradients while respecting the replicated border."""
        target = np.zeros((22, 22, 3))
        ref = Reference(target, target)
        ref.y[:] = np.arange(22)
        m, cut = partitions(ref, ref.y * 0, ref.y * 0, CFG)
        self.assertEqual(cut, 1.0)
        self.assertFalse(m["gradient"][:, [0, -1]].any())
        self.assertTrue(m["gradient"][:, 1:-1].all())

    def test_empty_and_coincident_quantiles(self):
        """Handle empty regions and coincident quantiles without invalid rates."""
        z = np.zeros((18, 19, 3))
        ref = Reference(z, z)
        self.assertTrue(ref.dim.all() and ref.hi.all())
        zero = ref.y
        masks, _ = partitions(ref, zero, zero, CFG)
        self.assertFalse(masks["gradient"].any() or masks["luminance"].any())
        data = region_totals(
            ref.before,
            dict.fromkeys(ARMS, ref.before),
            dict.fromkeys(ARMS, zero),
            dict.fromkeys(ARMS, dict(pos=zero, neg=zero)),
            zero,
            masks,
        )
        for part in PARTITIONS:
            self.assertEqual(sum(v["pixels"] for v in data if v["partition"] == part), zero.size)
        for v in data:
            row = region_rates(v)
            self.assertIsNone(row["O_persistent_neg_rate"])
            self.assertEqual(row["F-O_net_pos"], 0 if v["pixels"] else None)
            self.assertEqual(row["F_bias"], 0 if v["pixels"] else None)

    def test_reversals_and_reintroduction(self):
        """Distinguish restored raw errors from changes that reverse the error sign."""
        raw = np.array([2, 2, 0, 0, 2, 1], np.int8)
        x = np.array([1, 0, 2, 1, 2, 0], np.int8)
        z = np.array([2, 2, 0, 0, 0, 0], np.int8)

        def excess(a):
            """Assign known positive and negative magnitudes to the synthetic states."""
            return dict(pos=(a == 2) * 0.3, neg=(a == 0) * 0.1)

        row = pair_transition(raw, x, z, excess(x), excess(z))
        self.assertEqual(matrix(x, z).sum(), 6)
        for s in ("pos", "neg"):
            self.assertEqual(row["reintroduced_corrected_" + s], 1)
            self.assertEqual(row["reintroduced_reversed_" + s], 1)
        self.assertEqual(row["switch_in_neg"], 2)
        self.assertEqual(row["net_pos"], 0)
        self.assertEqual(row["net_neg"], 2)
        self.assertEqual(row["removed_reversed_pos"], 1)

    def test_signed_cancellation(self):
        """Allow signed shares above one and leave a canceled denominator undefined."""
        # Opposing scenes reduce the net change, so a subset can
        # explain more than the signed total.
        r = shares(dict(a=8, b=-3, c=-1), ["a", "b"])
        self.assertEqual(r["signed_share"], 1.25)
        self.assertEqual(r["abs_share"], 11 / 12)
        self.assertIsNone(shares(dict(a=5, b=-5), ["a"])["signed_share"])
        self.assertIsNone(shares(dict(a=0), ["a"])["abs_share"])

    def test_unbiased_sample_error(self):
        """Recover the expected standard error for a single nonzero sample."""
        samples = np.zeros((8, 3, 3, 3), np.float32)
        samples[0, 0, 0] = 1
        score, se, w = diagnostics(samples, CFG)
        self.assertEqual(score[0, 0], 1)
        self.assertAlmostEqual(se[0, 0], 1)
        self.assertEqual(se[1, 2], 0)
        self.assertAlmostEqual(float(w.mean()), 0.75, places=6)

    def test_extremal_windows_ties_and_missing(self):
        """Resolve tied crop sums and handle the absence of an eligible change."""
        z = np.zeros((20, 20))
        z[6, 9] = 1
        z[12, 12] = -2
        r = extrema(z, 4)
        self.assertEqual(r["increase"], dict(x=6, y=3, delta=1, present=True))
        self.assertEqual(r["decrease"], dict(x=9, y=9, delta=-2, present=True))
        self.assertFalse(extrema(z * 0, 4)["increase"]["present"])
        self.assertFalse(extrema(abs(z), 4)["decrease"]["present"])

    def test_duplicate_keys(self):
        """Reject duplicate composite keys when indexing scene records."""
        with self.assertRaises(AssertionError):
            indexed([dict(case="a"), dict(case="a")], ["case"])
