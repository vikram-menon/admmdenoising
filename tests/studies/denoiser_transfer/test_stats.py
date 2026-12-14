"""Validate paired transfer statistics with synthetic differences and control groups."""

import unittest

import numpy as np

from admmdenoising.studies.denoiser_transfer.stats import (
    BASE,
    interval,
    pair_values,
    parent_groups,
    transfer_vote,
    verdict,
    win_counts,
)
from admmdenoising.studies.pooled_variance.report import ci


class E06StatsTests(unittest.TestCase):
    """Check matching, bootstrap intervals and cross-family conclusions."""

    def test_bootstrap_implementation_matches_e05(self):
        """Compare the transfer bootstrap with the earlier pooled-variance implementation."""
        rng = np.random.default_rng(11)
        a, b = (rng.random((20, 3)) + 0.1 for _ in range(2))
        bounds = interval(a, b)
        for k in range(3):
            np.testing.assert_allclose(
                bounds[:, k], ci(list(zip(a[:, k], b[:, k]))), rtol=0, atol=1e-11
            )

    def test_two_levels_of_pairing_and_strict_ties(self):
        """Preserve both levels of pairing and apply the numerical tie boundary."""
        entries = [
            dict(parent=p, spp=s, repeat=i) for p in ("b", "a") for s in (32, 8) for i in (3, 2, 1)
        ]
        _, ix = parent_groups(entries)
        self.assertEqual(ix.shape, (2, 2, 3))
        self.assertEqual(ix[0, 0, 0], 11)
        values = np.array([1e-7, -1e-7, -2e-7, 3e-7])
        self.assertEqual(win_counts(values), (1, 2, 1))
        self.assertEqual(verdict(0, -1, 1), "tie")

    def test_matched_interaction_and_shuffle_average(self):
        """Calculate a matched interaction after averaging the shuffle controls."""
        keys = {str(i): i for i in range(8)}
        # Use the method index as its score so each operand and the mean of the five shuffled
        # controls can be checked by hand.
        metrics = np.arange(8, dtype=float)[None, :, None] * np.ones((3, 8, BASE))
        defs = [
            dict(candidate=["2"], baseline=["5"], interaction=["1", "7"]),
            dict(candidate=["0"], baseline=["1", "3", "5", "6", "7"], interaction=None),
        ]
        left, right, spread = pair_values(metrics, keys, defs)
        np.testing.assert_array_equal(left[:, 0] - right[:, 0], 3.0)
        np.testing.assert_allclose(right[:, 1], 4.4)
        np.testing.assert_array_equal(spread[1][0], 1.0)
        np.testing.assert_array_equal(spread[1][1], 7.0)

    def test_votes_require_coverage_and_distinct_families(self):
        """Allow votes only from distinct families with complete scene coverage."""
        a = dict(
            family="a",
            status="complete",
            observations=120,
            parents=20,
            delta_q=-0.01,
            hi_delta_q=-0.002,
        )
        b = dict(a, family="b", hi_delta_q=0.01)
        self.assertIn("uncertain", transfer_vote([a, b])["decision"])
        self.assertEqual(transfer_vote([a, dict(b, observations=119)])["decision"], "unassessed")
        with self.assertRaises(AssertionError):
            transfer_vote([a, a])
        self.assertIn("failed", transfer_vote([a, dict(b, delta_q=1e-7)])["decision"])


if __name__ == "__main__":
    unittest.main()
