"""Validate the pilot checkpoint workflow without executing the original render campaign."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, save_images, sha256, write_json
from admmdenoising.studies.pilot_checkpoints.report import summarize
from admmdenoising.studies.pilot_checkpoints.run import (
    Method,
    check_observation,
    evaluate_method,
    load_saved,
    matrix,
    output_paths,
)


class E01Tests(unittest.TestCase):
    """Exercise pilot inference and aggregation with lightweight controls."""

    def test_declared_matrix_and_crossed_controls(self):
        """Match the declared combinations of checkpoint, noise input and solver."""
        settings = read_json(Path("configs/pilot/frozen_ffdnet.json"))
        methods = {m.key: m for m in matrix(settings)}
        self.assertEqual(len(methods), 28)
        self.assertEqual(sum(m.step for m in methods.values()), 153)
        self.assertEqual(methods["1k-uniform-spatial-scalar"].rho, 1.0)
        self.assertEqual(methods["1k-spatial-uniform-single"].sigma_255, 15)
        self.assertEqual(methods["oidn-guides-firefly"].rho, 0.25)
        self.assertEqual(methods["oidn-guides-firefly"].strength, 0.9)

    def test_first_step_and_rho_one_identity(self):
        """Start every method at raw RGB and preserve it at every unit-penalty call."""
        raw = np.random.default_rng(102).uniform(0, 4, (5, 7, 3)).astype(np.float32)
        config = {"invariant_atol": 1e-6, "invariant_rtol": 1e-5}

        def denoise(image):
            """Apply a predictable affine change so a repeated input is easy to identify."""
            return 0.7 * image + 0.05

        single, baseline = evaluate_method(
            raw, Method("mock", "uniform", "single", step=1), denoise, None, None, config
        )
        self.assertEqual(baseline["forward_calls"], 1)
        for solver, rho, weight in (
            ("scalar", 1.0, 1.0),
            ("scalar", 0.25, 0.25),
            ("firefly", 1.0, np.linspace(0.3, 1.7, 35).reshape(5, 7)),
        ):
            inputs = []

            def track(image):
                """Record the input by value before applying the synthetic denoiser."""
                inputs.append(image.copy())
                return denoise(image)

            method = Method("mock", "uniform", solver, rho, step=8)
            prediction, stats = evaluate_method(raw, method, track, weight, single, config)
            self.assertTrue(stats["invariants_passed"])
            self.assertEqual(stats["forward_calls"], 8)
            self.assertEqual(len(stats["trace"]), 8)
            # Every trajectory shares its first input. Only unit scalar weight guarantees that
            # identity at every later step.
            np.testing.assert_allclose(inputs[0], raw, **dict(atol=1e-6, rtol=1e-5))
            if solver == "scalar" and rho == 1.0:
                for image in inputs:
                    np.testing.assert_allclose(image, raw, atol=1e-6, rtol=1e-5)
                np.testing.assert_allclose(prediction, single, atol=1e-6, rtol=1e-5)
            elif solver == "scalar":
                self.assertGreater(np.max(np.abs(inputs[1] - raw)), 0.01)

    def test_guides_and_byte_exact_sample_mean(self):
        """Require correctly shaped guides and byte-exact reconstruction of mean RGB."""
        y = np.ones((2, 2, 3), dtype=np.float32)
        bundle = {
            "beauty": y,
            "normal": y,
            "albedo": y,
            "depth": y[..., 0],
            "samples": np.stack((y * 0.0, y * 2.0)),
        }
        check_observation(bundle, 2, 2)
        with self.assertRaisesRegex(ValueError, "sample mean"):
            check_observation({**bundle, "beauty": y + 0.1}, 2, 2)
        with self.assertRaisesRegex(ValueError, "normal"):
            check_observation({**bundle, "normal": y[:, :1]}, 2, 2)

    def test_resume_checks_case_metadata_and_prediction_hash(self):
        """Reject cached cases after a metadata or prediction digest change."""
        method = Method("raw", "none", "raw")
        entry = {"case": "glossy-dev/08spp-r1", "split": "development", "input_sha256": "verified"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / entry["split"] / entry["case"]
            prediction = folder / "images.npz"
            self.assertIsNone(load_saved(root, entry, [method]))
            save_images(prediction, raw=np.ones(2, dtype=np.float32))
            row = {
                "case": entry,
                "results": {"raw": {"status": "ok"}},
                "prediction_sha256": sha256(prediction),
            }
            write_json(folder / "metrics.json", row)
            self.assertEqual(load_saved(root, entry, [method]), row)
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_saved(root, {**entry, "input_sha256": "changed"}, [method])
            with prediction.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_saved(root, entry, [method])
        with self.assertRaises(ValueError):
            output_paths("../old-study")

    def test_paired_reduction_uses_common_cases_and_equal_scene_weight(self):
        """Compare only shared cases and give each scene equal influence."""
        candidate, baseline = "1k-spatial-spatial-firefly", "1k-spatial-spatial-single"
        observations, rows = [], []
        for layout, spp, repeat, a, b in (
            ("glossy", 8, 1, 0.25, 0.5),
            ("glossy", 8, 2, 0.25, 0.5),
            ("glossy", 32, 1, 0.75, 0.5),
            ("rooms", 8, 1, 0.125, 0.5),
            ("rooms", 8, 2, None, 0.875),
            ("rooms", 32, 1, None, None),
        ):
            entry = {
                "split": "legacy",
                "case": f"{layout}/{spp}/{repeat}",
                "parent_scene": layout,
                "layout": layout,
                "family": layout,
                "spp": spp,
                "repeat": repeat,
            }
            observations.append(entry)
            for method, value in ((candidate, a), (baseline, b)):
                if value is not None or spp == 32:
                    rows.append(
                        {
                            **entry,
                            "reference": "A",
                            "status": "ok",
                            "method": method,
                            "q": value,
                            "rgb_rmse": 0.01,
                        }
                    )
        plan = {
            "cases": observations,
            "methods": [{"method": method} for method in (candidate, baseline)],
        }
        _, _, gains = summarize(rows, plan, 1e-7)
        selected = next(
            row
            for row in gains
            if row["reference"] == "A"
            and row["group"] == "all"
            and row["candidate"] == candidate
            and row["baseline"] == baseline
        )
        self.assertEqual((selected["expected"], selected["n"], selected["n_q"]), (6, 5, 4))
        self.assertEqual((selected["wins"], selected["ties"], selected["losses"]), (3, 0, 1))
        self.assertEqual(selected["candidate_mean_q"], 0.3125)
        self.assertEqual(selected["baseline_mean_q"], 0.5)
        self.assertEqual(selected["delta_q"], -0.1875)
        self.assertEqual(selected["gain_pct_q"], 37.5)


if __name__ == "__main__":
    unittest.main()
