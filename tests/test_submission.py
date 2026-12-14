"""Portable checks of the submission entry points and held-out design."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.__main__ import main, verify
from experiments.inputs import target
from experiments.reproduce import settings
from experiments.tables import flags, training, transfer


class SubmissionTests(unittest.TestCase):
    def test_reject_changed_manifest(self):
        """A truncated manifest must fail even if every listed member is present."""
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "manifest.json").write_text("{}")
            with self.assertRaises(SystemExit):
                verify(root)

    def test_refuse_overwrite(self):
        """A repeated command leaves existing scores untouched."""
        with TemporaryDirectory() as work:
            root = Path(work)
            assets = root / "assets"
            assets.mkdir()
            (assets / "manifest.json").write_text("{}")
            marker = root / "scores.csv"
            marker.write_text("original")
            with (
                patch(
                    "sys.argv",
                    ["experiments", "run", "--assets", str(assets), "--output", str(root)],
                ),
                patch("sys.stderr"),
            ):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(marker.read_text(), "original")

    def test_reference_mean(self):
        """Use both independent HDR references without rounding to float32."""
        with TemporaryDirectory() as work:
            root = Path(work)
            for index in [1, 2]:
                np.savez(root / f"reference-{index}.npz", beauty=np.full((2, 2, 3), index, "f"))
            self.assertEqual(target(root).dtype, np.float64)
            np.testing.assert_array_equal(target(root), 1.5)

    def test_held_out_design(self):
        """The E13 grid stays on development and E12 roles depend on conditioning."""
        cfg = json.loads(Path("configs/submission.json").read_text())["experiments"]
        self.assertEqual(len(cfg), 14)
        self.assertEqual(settings(cfg["E13"], "test-v2", "mixed-spatial")["rho"], [0.35])
        self.assertEqual(len(settings(cfg["E13"], "dev-v2", "mixed-spatial")["rho"]), 13)
        self.assertNotIn("shifted", settings(cfg["E12"], "test-v2", "mixed-uniform")["policies"])

    @unittest.skipUnless(
        Path("evidence/manifest.json").is_file(),
        "Extract the results ZIP to check recorded comparisons",
    )
    def test_recorded_comparisons(self):
        """Catch mismatched training arms and accidental rescaling of total flag counts."""
        self.assertEqual(len(transfer()), 5)
        self.assertAlmostEqual(training().iloc[5].gain_vs_scalar, 4.353634, places=5)
        self.assertEqual(flags().iloc[0].bright, 87394)
