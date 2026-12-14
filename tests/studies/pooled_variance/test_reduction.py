"""E05 checks of grid and scene reduction without renderer or denoiser calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from admmdenoising.studies.pooled_variance import run as driver
from admmdenoising.studies.pooled_variance.design import grid
from admmdenoising.studies.pooled_variance.report import balanced


class E05Reduction(unittest.TestCase):
    """Check complete trajectory reductions and missing-region handling."""

    def test_grid_trajectory_key_and_coverage(self):
        """Keep each trajectory's identity and both case scores through the grid reduction."""
        configs = grid()
        entries = [dict(case=str(i), split="dev-v2") for i in range(2)]

        def synthetic(folder, meta, *args, **kwargs):
            """Return two known error levels without running inference or reading render bundles."""
            folder.mkdir(parents=True)
            (folder / "receipt.json").write_bytes(b"{}")
            q = 0.5 if meta["entry"]["case"] == "0" else 0.25
            scores = {"mean": {"q": q, "rgb_rmse": 0.013}}
            return dict(
                wall_s=0.0,
                results=[dict(method=c["method"], denoiser_s=0.02, scores=scores) for c in configs],
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(driver, "ART", root),
                patch.object(driver, "REPORT", root),
                patch.object(driver, "process", side_effect=synthetic),
                patch.object(driver, "entry", side_effect=entries),
            ):
                rows = driver.run_stage(
                    "grid", [(None, 0, i) for i in range(2)], {}, configs, (None, None, "test")
                )
        self.assertEqual(len(rows), 1692)
        for row, original in zip(rows, configs, strict=True):
            self.assertEqual(row["method"], original["trajectory_id"])
            self.assertEqual((row["n_q"], row["n"], row["expected"]), (2, 2, 2))
            self.assertEqual(row["mean_q"], 0.375)

    def test_missing_regions_balance_by_parent_and_spp(self):
        """Preserve equal scene weight when a region is absent at one budget."""
        rows = [
            dict(parent=p, spp=s, r=x)
            for p, s, x in [("a", 8, 2), ("a", 8, 4), ("a", 32, 1), ("b", 8, None), ("b", 32, 6)]
        ]
        # Scene a averages to two after balancing budgets. Scene b contributes six because its only
        # defined region is at 32 spp.
        self.assertEqual(balanced(rows, "r"), 4)
        self.assertIsNone(balanced([rows[3]], "r"))
