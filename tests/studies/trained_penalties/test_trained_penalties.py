"""E11 invariants on constructed arrays only. No access to held-out pixels."""

import unittest
from unittest.mock import patch

import numpy as np

from admmdenoising.studies.bright_dark_errors.metrics import Reference
from admmdenoising.studies.sample_statistics.engine import continuation
from admmdenoising.studies.trained_penalties.export import equal, independent
from admmdenoising.studies.trained_penalties.figures import select
from admmdenoising.studies.trained_penalties.run import cold, maps, parity
from admmdenoising.studies.trained_penalties.sources import (
    SEEDS,
    C,
    key,
    path,
    validate_rgb,
    validate_trace,
)
from admmdenoising.studies.trained_penalties.stats import (
    ARMS,
    FIELDS,
    FITS,
    I,
    combine,
    draw_counts,
    gain,
    indices,
    joint,
    outcome,
    pair_rows,
    read_matrix,
    reduce_cases,
    resample,
)


class E11Checks(unittest.TestCase):
    """Verify the trained-penalty study using fabricated cases and score arrays."""

    def test_restricted_run_and_scope(self):
        """Reject run identifiers or observations outside the approved scope."""
        for wrong in ("e10-20261212-111111", "e11/../", "e11-latest"):
            with self.assertRaises(ValueError):
                path(wrong)
        self.assertEqual(C["split"], "test-v2")
        self.assertEqual(C["contrasts"][:2], ["P-S", "P-O"])
        self.assertEqual((len(ARMS), len(FITS), sum(C["expected_images"].values())), (8, 5, 2160))
        self.assertEqual(len({key(a, s) for a in FITS for s in SEEDS}), 15)

    def test_native_maps_are_fixed(self):
        """Require the same observation-derived maps across matched fitted models."""
        g = np.random.default_rng(47)
        a = g.random((8, 256, 256, 3), dtype=np.float32)
        guides = np.ones_like(a[0])
        c, w, meta = maps(dict(samples=a, albedo=guides, normal=guides, depth=guides[..., 0]))
        self.assertEqual(c.shape, (256, 256))
        np.testing.assert_array_equal(w["F"], w["F1"] / 2)
        self.assertTrue(np.all(w["S"] == 0.5))
        self.assertNotEqual(meta["P"]["w_sha256"], meta["F"]["w_sha256"])
        self.assertEqual(len({m["c_sha256"] for m in meta.values()}), 1)

    def test_exact_cached_first_step(self):
        """Match eight fresh calls with one cached call and seven new evaluations."""
        y = np.linspace(0, 1, 256 * 256 * 3, dtype=np.float32).reshape(256, 256, 3)
        w = np.full(y.shape[:2], 0.5, dtype=np.float32)
        calls = []

        def denoise(x):
            """Count denoiser invocations while returning a deterministic scaled image."""
            calls.append(1)
            return x * 0.65

        full = cold(y, w, denoise)
        self.assertEqual(len(calls), 8)
        ((_, z, trace),) = continuation(y, y * 0.65, {"denoiser_seconds": 0.5}, w, [8], denoise)
        self.assertEqual(len(calls), 15)
        self.assertTrue(parity(z, full)["exact"])
        self.assertEqual([r["step"] for r in trace], list(range(1, 9)))
        with self.assertRaises(AssertionError):
            validate_trace(trace[:-1])

    def test_integrity_and_parity_are_distinct(self):
        """Distinguish byte-level corruption from a numerically acceptable replay."""
        x = np.zeros((256, 256, 3), dtype="f")
        self.assertFalse(parity(x, x + 1e-6)["exact"])
        with self.assertRaises(AssertionError):
            parity(x, x + 1e-5)
        x[0, 0, 0] = 0.0003
        with self.assertRaises(AssertionError):
            parity(x, np.zeros_like(x))
        x[0, 0, 0] = 5
        validate_rgb(x, False)
        with self.assertRaises(AssertionError):
            validate_rgb(x)
        with self.assertRaises(AssertionError):
            validate_rgb(x.astype(float), False)

    def test_independent_signed_reversals_and_denominator(self):
        """Cross-check signed error reversals and the raw-error denominator."""
        t = np.ones((6, 7, 3))
        y, z = t.copy(), t.copy()
        y[0, 0], y[0, 1] = 0, 2
        z[0, 0], z[0, 1], z[0, 2] = 2, 0, 0
        check = independent(y, z, t)
        m, r = Reference(y, t).score(z)
        self.assertTrue(all(equal(x, (m | r)[k]) for k, x in check.items()))
        self.assertEqual((check["new_neg"], check["new_pos"], check["lost_highlights"]), (2, 1, 1))
        self.assertIsNone(independent(t, z, t)["q"])
        self.assertIsNone(gain(1, 0))
        self.assertFalse(equal(1, 1.0000000001))
        self.assertTrue(equal(1.0, 1.0000000001))

    def test_one_image_once_in_count_totals(self):
        """Count each frame once after combining training fits."""
        a = np.zeros((3, 12, len(FIELDS)))
        a[..., I["new_pos"]] = np.array([1, 2, 6])[:, None]
        a[:, :, 0] = np.arange(12)
        x = a.mean(axis=0)
        p = reduce_cases(x, indices("both", 2))
        np.testing.assert_allclose(p[:, 0], [2.5, 8.5])
        self.assertEqual(combine(p)[I["new_pos"]], 36)
        self.assertEqual(combine(reduce_cases(x, indices("32", 2)))[0], 7)

    def test_parent_draws_and_relative_effects(self):
        """Preserve paired scene draws when computing relative gains."""
        x = np.arange(3 * len(FIELDS)).reshape(3, -1).astype(float)
        b = draw_counts(3)
        v = resample(x, b)
        idx = np.random.default_rng(74011).integers(0, 3, (10000, 3))
        np.testing.assert_allclose(v[:, 0], x[idx, 0].mean(axis=1))
        np.testing.assert_allclose(v[:, -1], x[idx, -1].sum(axis=1))
        self.assertAlmostEqual(gain(0.7, 0.8), 12.5)
        self.assertEqual(outcome(1e-7), "tie")
        self.assertEqual(
            [joint(*v) for v in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1)]],
            ["both", "S only", "O only", "neither", "tie"],
        )

    def test_pairing_avoids_guided_pseudoreplication(self):
        """Avoid treating one guided prediction as three independent fitted results."""
        values = {a: np.ones((3, 3 if a in FITS else 1, 1, len(FIELDS))) for a in ARMS}
        values["P"][:, :, 0, 0] = [0.4, 0.5, 0.6]
        e = dict(
            case="x/08spp-r1", parent="x", family="x", spp=8, repeat=1, first_seed=0, last_seed=7
        )
        data = list(pair_rows(values, [e]))
        self.assertEqual(len(data), 3 * (8 * 4 + 3))
        # OptiX has no training seed. Compare it once per reference with the average trained score.
        control = [r for r in data if r["contrast"] == "P-OptiX"]
        self.assertEqual(len(control), 3)
        self.assertTrue(all(r["q_delta"] == -0.5 and r["level"] == "case" for r in control))

    def test_reject_duplicate_or_missing_keys(self):
        """Require complete, unique score keys from the correct split."""
        cases = [
            dict(case=f"{i:02d}/{s:02d}spp-r{n}", parent=f"{i:02d}")
            for i in range(20)
            for s in (8, 32)
            for n in (1, 2, 3)
        ]
        row = dict.fromkeys(FIELDS, "1")
        row.update(
            cases[0], training_seed="62026", reference="mean", arm="O", status="ok", split="test-v2"
        )
        for bad in ([], [row, row], [dict(row, split="dev-v2")]):
            with (
                patch("admmdenoising.studies.trained_penalties.stats.rows", return_value=bad),
                self.assertRaises(AssertionError),
            ):
                read_matrix(path("e11-20261212-000000"), cases)

    def test_lower_median_and_nearest_seed_ties(self):
        """Select the lower median and break nearest-fit ties by seed."""
        x = {f"x{i:03d}": dict(zip(SEEDS, [1.0, 1.0, 4.0])) for i in reversed(range(120))}
        records = list(select(x))
        self.assertEqual([r["case"] for r in records], ["x000", "x059", "x119"])
        self.assertTrue(all(r["training_seed"] == 62026 and r["mean_delta"] == 2 for r in records))
