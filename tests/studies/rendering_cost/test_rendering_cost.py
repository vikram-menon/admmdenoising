"""E07 contracts. Local only. No Colab calls or audit/test images."""

import unittest
from pathlib import Path

import numpy as np

from admmdenoising.core.solver import solve as standard
from admmdenoising.core.weights import sample_scores
from admmdenoising.studies.rendering_cost.plan import (
    E05,
    C,
    audit_recipe,
    draw_plan,
    read_json,
    roster,
    schedule,
)
from admmdenoising.studies.rendering_cost.relock import corrected_draws
from admmdenoising.studies.rendering_cost.worker import Stats, diagnostics, solve, weights


class TimingContracts(unittest.TestCase):
    def test_matrix_and_order(self):
        """Check that matrix and order."""
        m = roster()
        self.assertEqual(len(m), 35)
        self.assertEqual(sum(v["solver"] == "single" for v in m.values()), 12)
        self.assertEqual(sum(v["step"] == 8 for v in m.values()), 16)
        self.assertEqual(m["matched/optix/k2/scalar@8"]["rho"], 0.5)
        blocks = schedule(m)
        self.assertEqual(blocks, schedule(m))
        self.assertEqual(
            [b["stage"] for b in blocks[::10]],
            ["core", "high", "spatial", "drunet", "optix", "bm3d"],
        )
        expected = {
            (p, k, s, t) for p in C["parents"] for k in m for s in range(1, 4) for t in range(1, 4)
        }
        jobs = [(b["parent"], *j) for b in blocks for j in b["jobs"]]
        self.assertEqual(len(jobs), 3150)
        self.assertEqual(set(jobs), expected)
        self.assertTrue(all(len(b["jobs"]) == 117 for b in blocks[:10]))

    def test_seeds_and_guard(self):
        """Check that seeds and guard."""
        rec = audit_recipe(read_json(E05 / "split-seeds.json"))
        draws = draw_plan(rec)
        fixed = corrected_draws(draws)
        self.assertEqual(sorted(fixed), C["parents"])
        for p, arm in fixed.items():
            for key, v in arm.items():
                spp = int(key.split("-")[0])
                if spp <= 32:
                    self.assertEqual(v, draws[p][key])
                    self.assertEqual(len(v["stack"]), spp)
                else:
                    self.assertEqual(len(v["native"]) * 32, spp)
        with self.assertRaises(AssertionError):
            draw_plan({"forbidden": {"split": "test-v2"}})

    def test_streaming(self):
        """Check that streaming."""
        rng = np.random.default_rng(74007)
        for s in (8, 32):
            rgb = rng.uniform(size=(s, 24, 32, 3)).astype("f")
            rgb[:, 0] = 0
            rgb[:, :, 2] = 1
            rgb[0, 10, 20] = 50
            guides = dict(
                normal=np.ones((24, 32, 3), "f"),
                depth=np.ones((24, 32), "f"),
                albedo=np.ones((24, 32, 3), "f"),
            )
            guides["normal"][:, 16:] = 0
            st = Stats(True, True)
            for a in rgb:
                st.add(a)
            self.assertTrue(np.array_equal(st.total / s, rgb.mean(0, dtype=float)))
            full = sample_scores(rgb, **guides, brightness_floor=0.01)
            maps = st.maps(guides)
            np.testing.assert_allclose(maps["firefly"], full["firefly"], rtol=0, atol=2e-6)
            np.testing.assert_allclose(maps["pooled"], full["pooled-relative"], rtol=0, atol=2e-6)
            specs = roster()
            a, w = weights(specs[f"matched/1k-spatial/k8/pooled@{s}"], maps)
            b, u = weights(specs[f"matched/1k-spatial/k8/scalar@{s}"], maps)
            self.assertTrue(np.array_equal(a, b))
            self.assertAlmostEqual(float(w.mean()), float(u.mean()), 6)
            self.assertGreater(w.min(), 0)

    def test_solver_and_calls(self):
        """Check that solver and calls."""
        y = np.random.default_rng(7).uniform(size=(16, 16, 3)).astype("f")

        def D(v):
            """Return D for test e07."""
            return 0.78 * v + 0.02

        for rho in (1, 0.75, 0.125):
            calls = []
            w = np.full(y.shape[:2], rho, "f")
            out, h = solve(
                y, w, dict(step=8, solver="scalar", rho=rho), lambda x: calls.append(x) or D(x)
            )
            self.assertEqual(len(calls), 8)
            self.assertTrue(np.array_equal(calls[0], y))
            if rho == 1:
                self.assertTrue(all(np.array_equal(x, y) for x in calls))
                self.assertTrue(np.array_equal(out, D(y)))
            self.assertEqual(len(diagnostics(h, w, None)), 8)
            np.testing.assert_allclose(out, standard(y, w, D, 8).image, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
