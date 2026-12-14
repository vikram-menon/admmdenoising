"""Check pooled-variance controls using synthetic samples and development outcomes."""

import unittest

import numpy as np

from admmdenoising.core.weights import _pool, penalty_map, sample_scores
from admmdenoising.studies.pooled_variance.design import boundaries, grid, select, transfer
from admmdenoising.studies.pooled_variance.maps import Maps, flat_pool
from admmdenoising.studies.sample_statistics.maps import rank_match


class E05Ablations(unittest.TestCase):
    """Verify penalty construction and the mapping from labels to physical predictions."""

    def test_eligibility_and_donor_histograms(self):
        """Keep donor values intact when changing their spatial arrangement."""
        z = np.ones((13, 11), "f")
        rgb = np.zeros((*z.shape, 3), "f")
        rgb[..., 1] = 1
        samples = np.random.default_rng(103).random((8, *rgb.shape), dtype="f")
        samples[..., :2, :2, :] = 0
        d = dict(samples=samples, normal=rgb, albedo=rgb, depth=z)
        a = Maps(d)
        c = a.conditioning("spatial", 15)[0].copy()
        scores = sample_scores(samples, rgb, z, rgb, 0.01)
        self.assertTrue(np.array_equal(a.fire, scores["firefly"]))
        self.assertTrue(np.array_equal(a.pooled, scores["pooled-relative"]))
        self.assertTrue(np.array_equal(a.pooled, a.flat))
        v = samples[0, ..., 0].astype(float)
        np.testing.assert_array_equal(flat_pool(v), _pool(v, rgb, z, rgb))
        # Introduce a depth discontinuity without changing the rays. Only the guided pool should
        # now reject neighbors across the boundary.
        z[:, 5:] = 20
        b = Maps(d)
        self.assertFalse(np.array_equal(b.flat, b.pooled))
        for rho in (0.5, 0.75, 16.0):
            pooled = b.weight("pooled", rho, 0.9)
            fire = b.weight("firefly", rho, 0.9)
            for seed in range(12026, 12031):
                q = b.weight("pool-shuffled", rho, 0.9, seed)
                np.testing.assert_array_equal(np.sort(q, None), np.sort(pooled, None))
            permutation = b.weight("histogram", rho, 0.9, 12026)
            np.testing.assert_array_equal(permutation, rank_match(fire, b.raw))
            np.testing.assert_array_equal(np.sort(permutation, None), np.sort(fire, None))
            self.assertFalse(np.array_equal(permutation, rank_match(fire, b.pooled)))
            self.assertAlmostEqual(float(q.mean(dtype=float)), rho, places=5)
        np.testing.assert_array_equal(b.conditioning("spatial", 15)[0], c)

    def test_full_grid_and_aliases(self):
        """Require the full grid and reuse shared predictions through method aliases."""
        configs = grid()
        self.assertEqual(len({m["method"] for m in configs}), 1692)

        def dummy(methods):
            """Assign complete scores favoring small penalties to trigger boundary extensions."""
            return [
                dict(
                    **m,
                    n_q=60,
                    n=60,
                    expected=60,
                    mean_q=1 + (m["rho"] or 0),
                    mean_rgb_rmse=0.1,
                    mean_denoiser_seconds=0.002 * m["step"],
                )
                for m in methods
            ]

        rows = dummy(configs)
        jobs, why = boundaries(rows)
        self.assertTrue(jobs and why)
        choices, strength = select(rows + dummy(jobs))
        self.assertEqual(len(strength), 168)
        t = transfer(choices, dummy(strength))
        self.assertEqual(len(t["methods"]), len(set(t["aliases"].values())))
        self.assertEqual(len(t["pairs"]["pool/retuned/k8/pooled-shuffle"][1]), 5)
        self.assertEqual(t["aliases"]["e03/spatial-2/winner"], t["aliases"]["pool/fixed/k2/pooled"])
        self.assertIn("r0.03125", t["aliases"]["pool/retuned/k2/pooled"])
        self.assertIn("cap5x8", t["aliases"]["1k-spatial/cap"])
        self.assertIn("cap3x8", t["aliases"]["oidn/cap"])
