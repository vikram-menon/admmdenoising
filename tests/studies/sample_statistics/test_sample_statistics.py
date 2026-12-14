"""E03 tests do not read any scene, checkpoint or reference."""

import inspect
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import penalty_map
from admmdenoising.studies.sample_statistics.design import condition, design
from admmdenoising.studies.sample_statistics.engine import continuation, digest, forward
from admmdenoising.studies.sample_statistics.maps import (
    concentration,
    deficit,
    dominance,
    estimator_weights,
    halves,
    low_spp,
    predict_half,
    rank_match,
    response,
    scale,
    sparse,
    split_gains,
)
from admmdenoising.studies.sample_statistics.run import read_case, write_case


class E03Tests(unittest.TestCase):
    """Test per-pixel estimators and their integration with solver continuation."""

    def setUp(self):
        """Prepare reproducible sample arrays and experiment settings."""
        self.cfg = read_json(Path("configs/protocols/sample_estimators.json"))
        self.rng = np.random.default_rng(74003)

    def test_exact_matrix(self):
        """Check the exact number and membership of scheduled comparison cells."""
        plan = {
            "config": read_json(Path("configs/protocols/sample_statistics.json")),
            "estimators": self.cfg,
        }
        dev = list(design(plan, "development"))
        self.assertEqual(len(dev), len(set(dev)))
        self.assertEqual(len(dev), 396 + 120 + 330)
        self.assertFalse(any(j[0] == "oracle" for j in dev))
        for sid, (_, k, _, _) in self.cfg["settings"].items():
            part = [j for j in dev if j[0] == "estimators" and j[1] == sid]
            self.assertEqual(len(part), 44)
            self.assertEqual(len({j[3] for j in part}), 1)
            self.assertEqual(sum(j[5] == k + 2 for j in part), 2)

    def test_concentration_identity_and_limits(self):
        """Verify concentration identities for uniform and highly uneven contributions."""
        l = np.array(
            [[10, 10, 0, 0, 0, 0, 0, 0], [10, 2, 2, 2, 1, 1, 1, 1], [1] * 8, [1] + [0] * 7, [0] * 8]
        ).T
        ess, _, zero, err = concentration(l)
        self.assertEqual(dominance(l)[0], dominance(l)[1])
        self.assertGreater(ess[0], ess[1])
        np.testing.assert_equal(ess[2:], [0, 0.875, 0])
        self.assertTrue(zero[4])
        self.assertLess(err, 1e-12)
        np.testing.assert_equal(scale(np.zeros(4)), np.zeros(4))

    def test_geometry_hole_edge_and_border(self):
        """Prevent incompatible geometry and image borders from supplying false neighbors."""
        m = np.ones((7, 7))
        m[3, 3] = 0
        n = np.zeros((*m.shape, 3))
        a = n.copy()
        z = np.ones_like(m)
        t, count, _ = deficit(m, n, z, a)
        self.assertEqual(t[3, 3], 1)
        self.assertEqual(count[0, 0], 8)
        a[:, :4] = 1
        m[:, :4] = 0
        self.assertTrue((deficit(m, n, z, a)[0] == 0).all())
        z[3, 3] = 0
        self.assertEqual(deficit(m, n, z, a)[1][3, 3], 0)

    def test_ties_histograms_and_zero_support(self):
        """Check ranked placement under ties and maps with no positive support."""
        f = np.array([[0, 0, 0, 0.5], [0, 0.5, 0.5, 0.5]])
        self.assertFalse(sparse(f, 0.1)[0].any())
        hist = penalty_map(f, 0.75, 0.9)
        for rev in (False, True):
            matched = rank_match(hist, f, rev)
            np.testing.assert_equal(np.sort(hist, axis=None), np.sort(matched, axis=None))
            self.assertTrue(np.array_equal(matched, rank_match(hist, f, rev)))
        scores = {k: f for k in [*self.cfg["native"][1:], "relative-variance", "split-advantage"]}
        scores.update({f"sparse-{p}": sparse(f, p / 100)[0] for p in self.cfg["sparse_percent"]})
        weights = estimator_weights(scores, scores, 0.75, self.cfg)
        self.assertEqual(len(weights), 41)
        for k, (w, _, _) in weights.items():
            self.assertTrue(np.isfinite(w).all() and np.all(w > 0))
            if "sparse" in k:
                np.testing.assert_equal(w, weights["scalar"][0])

    def test_signed_then_clip_swap_and_isolation(self):
        """Combine signed gains before clipping and isolate the two sample halves."""
        a = np.zeros((2, 2, 3))
        b = a + 1
        u, v, pos = split_gains(a, b, b, a + 2)
        self.assertTrue((u > 0).all() and (v < 0).all() and not pos.any())
        np.testing.assert_equal(split_gains(b, a + 2, a, b), (v, u, pos))
        i, j = halves(8)
        samples = self.rng.random((8, 2, 2, 3), dtype=np.float32)

        def half(stack):
            """Denoise only the supplied sample subset using the mocked RGB filter."""
            return predict_half(stack, "oidn", None, None, None, None)

        from unittest.mock import patch

        with patch("admmdenoising.studies.sample_statistics.maps.RGBFilter") as adapter:
            adapter.return_value.__enter__.return_value.side_effect = lambda x: x * 0.7
            _, d = half(samples[i])
            # Perturb only the opposite half. Its rays must have no
            # influence on the first half's prediction.
            samples[j] *= 10
            np.testing.assert_equal(d, half(samples[i])[1])
            np.testing.assert_equal(adapter.call_args.args, (None, (2, 2, 3)))

    def test_reuse_fixed_c_and_call_counts(self):
        """Use one first call for several prefixes while holding conditioning fixed."""
        y = self.rng.random((6, 6, 3), dtype=np.float32)
        f = self.rng.random((6, 6))
        c, _ = condition(f, "positive", 15)
        before = digest(c)
        for alpha in (0, 0.25, 0.5, 0.75, 0.9):
            seen = []

            def denoise(v):
                """Record each noise-field digest and return a conditioning-dependent prediction."""
                seen.append(digest(c))
                return v * 0.8 + c[..., None]

            w = penalty_map(f, 0.75, alpha)
            d, info = forward(denoise, y, None)
            results = list(continuation(y, d, info, w, {3, 5}, denoise))
            self.assertEqual(seen, [before] * 5)
            for k, z, t in results:
                self.assertEqual(len(t), k)
                np.testing.assert_allclose(z, solve(y, w, denoise, k).image, atol=1e-6)
        for name in ("positive-equal", "inverse-equal"):
            self.assertAlmostEqual(condition(f, name, 15)[1]["packed_mean"], 15 / 255, 7)

    def test_reference_exclusion_and_resume_validation(self):
        """Keep references out of inference and reject inconsistent cached case metadata."""
        for fn in (low_spp, response, estimator_weights, predict_half):
            self.assertFalse(
                {"reference", "target", "references"}.intersection(inspect.signature(fn).parameters)
            )
        y = self.rng.random((6, 6, 3), dtype=np.float32)
        z = solve(y, 0.5, lambda x: x * 0.8, 3).image
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_case(path, {}, {"z": z}, {"case": "a"})
            read_case(path, {"case": "a"})
            with np.load(path / "arrays.npz") as arrays:
                restored = arrays["z"]
                self.assertNotEqual(np.mean((restored - y) ** 2), np.mean((restored - y * 2) ** 2))
                np.testing.assert_equal(restored, z)
            with self.assertRaises(ValueError):
                read_case(path, {"case": "b"})
            (path / "arrays.npz").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                read_case(path)


if __name__ == "__main__":
    unittest.main()
