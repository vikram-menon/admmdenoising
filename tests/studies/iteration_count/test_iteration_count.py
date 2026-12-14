"""Exercise the iteration grid and replay schedule without running a benchmark."""

import unittest
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.core.solver import solve
from admmdenoising.studies.iteration_count.run import (
    Trajectory,
    grid_jobs,
    penalty_for,
    trajectory,
)
from admmdenoising.studies.iteration_count.select import (
    boundary_jobs,
    development_replay,
    pick_by_k,
    replay_jobs,
    shortest_within,
    strength_jobs,
    winner,
)


class E02Tests(unittest.TestCase):
    """Check trajectory coverage and decisions under controlled scores."""

    @classmethod
    def setUpClass(cls):
        """Load the pilot settings and iteration axes used to build test schedules."""
        cls.config = read_json(Path("configs/protocols/iteration_count.json"))
        e01 = read_json(Path(cls.config["e01_config"]))
        cls.manifest = {
            "config": e01,
            "e02_config": cls.config,
            "settings": read_json(Path(e01["settings"])),
        }

    def test_main_grid_and_sigma_sensitivity(self):
        """Require unique trajectory keys and all registered step counts."""
        jobs = grid_jobs(self.config)
        self.assertEqual(len(jobs), 252)
        self.assertEqual(len({Trajectory(**j["trajectory"]).key for j in jobs}), 252)
        self.assertEqual(sum(len(j["steps"]) for j in jobs), 1692)
        for j in jobs:
            if j["trajectory"]["solver"] == "single":
                self.assertEqual(j["steps"], [1])
            else:
                self.assertEqual(j["steps"], [2, 3, 4, 6, 8, 12, 16])

    def test_prefixes_and_direct_baselines(self):
        """Match saved trajectory prefixes against the corresponding direct calls."""
        y = np.arange(60, dtype=np.float32).reshape(4, 5, 3) / 100
        score = np.linspace(0, 1, 20).reshape(4, 5)
        denoise = lambda x: np.asarray(np.sqrt(x + 1) - 0.9, dtype=np.float32)
        for job in (
            Trajectory("frozen", 15, "scalar", 2, 0),
            Trajectory("1k-spatial", 15, "firefly", 0.25, 0.5),
        ):
            penalty = penalty_for(job, score)
            images, trace, _ = trajectory(y, denoise, job, [2, 4, 6], penalty)
            np.testing.assert_allclose(images[1], denoise(y), rtol=0, atol=5e-7)
            for k in (2, 4, 6):
                np.testing.assert_array_equal(images[k], solve(y, penalty, denoise, k).image)
            self.assertEqual([r["step"] for r in trace], list(range(1, 7)))
            self.assertIn("dual_rms", trace[-1])
        repeat, trace, _ = trajectory(y, denoise, Trajectory("frozen", 15, "repeat"), [3], None)
        np.testing.assert_array_equal(repeat[3], denoise(denoise(denoise(y))))
        self.assertNotIn("dual_rms", trace[-1])

    def test_selection_tie_coverage_and_short_budget(self):
        """Handle incomplete candidates, near-ties and the shortest acceptable budget."""

        def candidate(key, step, q, n=18, cost=1.0):
            """Create a candidate with explicit coverage, cost and error."""
            return {
                "method": key,
                "step": step,
                "mean_q": q,
                "n_q": n,
                "expected": 18,
                "mean_denoiser_seconds": cost,
            }

        pool = [
            candidate("best", 8, 0.2),
            candidate("short", 2, 0.201),
            candidate("too-high-error", 1, 0.21),
            candidate("partial", 1, 0.1, n=17),
        ]
        best = winner(pool, 1e-7)
        self.assertEqual(best["method"], "best")
        self.assertEqual(shortest_within(pool, best, 0.01, 1e-7)["method"], "short")
        tied = [
            candidate("slower", 2, 0.2, cost=0.2),
            candidate("faster", 2, 0.20000005, cost=0.1),
            candidate("longer", 3, 0.2, cost=0.1),
        ]
        self.assertEqual(winner(tied, 1e-7)["method"], "faster")

    def test_boundary_strength_and_replay_schedules(self):
        """Check which extra settings and saved prefixes each selection stage requests."""
        rows = []
        for request in grid_jobs(self.config):
            params = request["trajectory"]
            job = Trajectory(**params)
            for step in request["steps"]:
                # Force the best penalty to the lower edge to exercise the extension schedule
                # without loading any predictions.
                rho_error = abs((job.rho or 0.0625) - 0.0625)
                rows.append(
                    {
                        **params,
                        "method": job.key,
                        "step": step,
                        "mean_q": 0.25 + rho_error / 100 - step / 1000,
                        "mean_rgb_rmse": 0.004,
                        "n": 18,
                        "n_q": 18,
                        "expected": 18,
                        "mean_denoiser_seconds": step / 100,
                    }
                )
        extension, triggers = boundary_jobs(self.manifest, rows)
        self.assertTrue(triggers)
        self.assertEqual({j["trajectory"]["rho"] for j in extension.registry()}, {0.03125})
        self.assertEqual(
            {j["trajectory"]["solver"] for j in extension.registry()}, {"scalar", "firefly"}
        )
        choices = pick_by_k(self.manifest, rows)
        self.assertEqual(len(choices), 8)
        scalar = choices["1k-spatial/main"]["per_k"]["8"]["scalar"]["trajectory"]
        matched = choices["1k-spatial/main"]["per_k"]["8"]["matched_firefly"]["trajectory"]
        self.assertEqual(
            (scalar["rho"], scalar["sigma_255"]), (matched["rho"], matched["sigma_255"])
        )
        self.assertEqual((scalar["alpha"], matched["alpha"]), (0, 0.9))
        self.assertEqual(
            {j["trajectory"]["alpha"] for j in strength_jobs(self.manifest, choices).registry()},
            {0.25, 0.5, 0.75},
        )
        replay, pairs, curves = replay_jobs(self.manifest, choices, [])
        self.assertEqual(len({(r["lane"], r["contrast"]) for r in pairs}), len(pairs))
        self.assertEqual(len({(r["lane"], r["curve"], r["step"]) for r in curves}), len(curves))
        dev = development_replay(replay, rows)
        self.assertLess(
            sum(len(j["steps"]) for j in dev.registry()),
            sum(len(j["steps"]) for j in replay.registry()),
        )
        self.assertTrue(all(set(j["save_steps"]) <= set(j["steps"]) for j in dev.registry()))


if __name__ == "__main__":
    unittest.main()
