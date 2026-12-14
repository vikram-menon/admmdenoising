"""Synthetic fixtures for locked E07 aggregation and missing-data behavior."""

import unittest

import numpy as np

from admmdenoising.studies.rendering_cost.plan import C, roster
from admmdenoising.studies.rendering_cost.score import audit_file, metrics, target
from admmdenoising.studies.rendering_cost.stats import (
    INTERVALS,
    SCORES,
    aggregate,
    budget_summary,
    comparisons,
    compute_budgets,
    draws,
    equivalent,
    frontier,
    paired,
    reduce_seeds,
    sensitivity,
)


class Measurements(unittest.TestCase):
    """Test timing summaries with synthetic scenes and known error rankings."""

    def test_image_and_reference(self):
        """Cross-check image errors and masks for a fixed reference."""
        x = np.linspace(0.0, 1.0, 24).reshape(2, 4, 3)
        y = x + 0.2
        a = metrics(y, x - 0.1, target(x))
        self.assertAlmostEqual(a["rgb_rmse"], 0.1)
        self.assertAlmostEqual(a["q"], 0.5)
        self.assertEqual(a["dim_n"], 2)
        self.assertEqual(a["highlight_n"], 1)
        self.assertAlmostEqual(a["dim_rmse"], 0.1, 6)
        self.assertAlmostEqual(a["highlight_bias"], -0.1, 6)
        self.assertIsNone(metrics(x, y, target(x))["q"])
        with self.assertRaises(ValueError):
            audit_file("outside", 8, 3)

    def test_first_reach_differs_from_fastest(self):
        """Distinguish the lowest qualifying sample count from the fastest qualifying run."""
        # Deliberately make 64 spp faster than 32 spp so sorting by sample count cannot also solve
        # the timing comparison.
        pts = [
            dict(key=f"raw@{s}", spp=s, rgb_rmse=e, total_s=t)
            for s, e, t in [(8, 2, 1), (32, 1, 4), (64, 0.8, 3)]
        ]
        result = equivalent(dict(rgb_rmse=1.2, total_s=6), pts)
        self.assertEqual(result["lowest_spp"], 32)
        self.assertEqual(result["fastest_spp"], 64)
        self.assertEqual(result["qualifier_speedup_x"], 2)
        miss = equivalent(dict(rgb_rmse=0.79, total_s=7), pts)
        self.assertTrue(miss["unreachable"])
        self.assertIsNone(miss["qualifier_speedup_x"])
        self.assertEqual(frontier(pts), {"raw@8", "raw@64"})

    def test_parent_bootstrap(self):
        """Resample whole scenes together across both methods."""
        self.assertTrue(
            np.array_equal(draws(10), np.random.default_rng(74007).integers(10, size=(10000, 10)))
        )
        data = paired([1, 2, 3], [2, 4, 6])
        self.assertEqual(data["wins"], 3)
        self.assertEqual(data["gain_pct"], 50.0)
        self.assertEqual(data["gain_lo"], 50.0)
        self.assertEqual(data["gain_hi"], 50.0)
        self.assertEqual(data["delta"], -2.0)
        self.assertLess(data["hi"], 0.0)
        self.assertEqual(paired([1.00000001], [1])["ties"], 1)

    def test_budgets_and_medians(self):
        """Use observed times and the specified median reductions in budget comparisons."""
        cases = []
        specs = roster()
        for i, p in enumerate(C["parents"]):
            for k in ("raw@32", "oidn/single@8"):
                for seed, t in enumerate((1.0, 2.0, 30.0), 1):
                    quality = 0.4 if k.startswith("oidn") else 1.0
                    cost = (i + 1) * t * (2 if quality == 1 else 1)
                    cases.append(
                        dict(
                            **specs[k],
                            parent=p,
                            reference="mean",
                            key=k,
                            family=p,
                            repeat=seed,
                            guide_acquisition=quality != 1,
                            **{m: cost for m in INTERVALS},
                            **{m: quality for m in SCORES},
                        )
                    )
        data = reduce_seeds(cases)
        agg = aggregate(data)
        self.assertEqual(agg["mean", "ALL", "raw@32"]["total_s"], 22)
        self.assertEqual(agg["mean", "ALL", "oidn/single@8"]["total_s"], 11)
        table = {**data, **agg}
        budgets, _ = compute_budgets(table)
        results = budget_summary(table, budgets)
        r = next(
            r for r in results if r["anchor"] == "raw@32" and r["candidate"] == "oidn/single@8"
        )
        self.assertEqual(r["overruns"], 0)
        self.assertEqual(r["both_count"], 10)
        self.assertAlmostEqual(r["delta_rgb_rmse"], -0.6)
        self.assertIsNone(
            next(
                r["candidate_speedup_at_anchor_quality_x"]
                for r in results
                if r["candidate"] == "raw@32" and r["anchor"] == "oidn/single@8"
            )
        )
        self.assertEqual(len(aggregate(reduce_seeds(cases[:-3]))), 1)
        with self.assertRaises(AssertionError):
            reduce_seeds(cases[:-1])

    def test_sign_switches(self):
        """Identify paired effects that change direction under another reference."""
        entries = [
            dict(
                contrast="penalty",
                candidate="x",
                baseline="y",
                metric="q",
                spp="both",
                reference=r,
                delta=d,
            )
            for r, d in (("mean", -0.005), ("A", -0.01), ("B", 0.0001))
        ]
        self.assertTrue(sensitivity(entries)[0]["reversal"])
        entries[-1]["delta"] = 1e-9
        self.assertFalse(sensitivity(entries)[0]["reversal"])


if __name__ == "__main__":
    unittest.main()
