import unittest
from pathlib import Path

import numpy as np

from admmdenoising.studies.pooled_variance.data import (
    CONFIG,
    INPUTS,
    REPORT,
    SPLITS,
    canonical,
    flagged,
    read_inputs,
    read_json,
    ref_qa,
    seeds,
    sha256,
    validate_bundle,
)
from admmdenoising.studies.pooled_variance.metrics import hdr, hdr_errors
from admmdenoising.studies.pooled_variance.scenes import PLANS, recipe


class E05Dataset(unittest.TestCase):
    def test_stratified_assignment_and_exact_ranges(self):
        """Check that stratified assignment and exact ranges."""
        plan = read_json(REPORT / "split-seeds.json")
        self.assertEqual(sha256(CONFIG), plan["config_sha256"])
        rng = np.random.default_rng(74005)
        index = {r["id"]: r for r in plan["parents"]}
        self.assertEqual(len(index), 90)
        for family, rows in PLANS.items():
            group = [
                index[recipe(family, int(i))["id"]]["split"] for i in rng.permutation(len(rows))
            ]
            expected = (
                (["train-v2"] * 5 + ["dev-v2"] * (len(rows) - 9) if len(rows) > 4 else [])
                + ["audit-v2"] * 2
                + ["test-v2"] * 2
            )
            self.assertEqual(group, expected)
        for field in ("parent", "geometry", "asset_sha256"):
            self.assertEqual(len({r[field] for r in index.values()}), 90)
        self.assertTrue(
            set(plan["v1_geometry"].values()).isdisjoint(r["geometry"] for r in index.values())
        )
        used = [
            k
            for r in index.values()
            for s, rp in INPUTS + [(0, 1), (0, 2)]
            for k in seeds(r, s, rp, 16384)
        ]
        self.assertEqual(used, list(range(10_000_000, 10_056_880)))
        self.assertGreater(used[0], plan["v1_max_seed"])
        self.assertLess(used[-1], plan["config"]["e07_reserved"][0])
        test = [r for r in index.values() if r["split"] == "test-v2"]
        self.assertEqual(
            read_json(REPORT / "reserved-plan.json"), dict(count=20, sha256=canonical(test))
        )

    def test_reference_threshold_and_median(self):
        """Check that reference threshold and median."""
        b = np.full((2, 2, 3), 2.0)
        raw = [b + 3, b + 2.5, b + 80]
        self.assertFalse(flagged(ref_qa(b, b, raw)))
        a = b + 1
        self.assertTrue(flagged(ref_qa(a, b, raw)))
        self.assertEqual(ref_qa(a, b, raw)["all"]["median_raw32"], 2.5)
        self.assertFalse(flagged(ref_qa(a, b, [b + 4.5] * 3)))
        self.assertTrue(flagged(ref_qa(a, b, [b + 0.5] * 3)))

    def test_data_contract(self):
        """Check that data contract."""
        rgb = np.zeros((256, 256, 3), "f")
        d = dict(
            samples=np.zeros((8, 256, 256, 3), "f"),
            beauty=rgb.copy(),
            normal=rgb.copy(),
            albedo=rgb.copy(),
            depth=np.ones((256, 256), "f"),
            valid=np.ones((256, 256), bool),
        )
        validate_bundle(d, 8)
        d["samples"][0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            validate_bundle(d, 8)
        d["beauty"][0, 0] = 1 / 8
        d["valid"][0, 0] = False
        with self.assertRaises(AssertionError):
            validate_bundle(d, 8)

    def test_seal_before_file_access(self):
        """Check that seal before file access."""
        for split in ("test-v2", "train-v2", "heldout"):
            with self.assertRaises(ValueError):
                read_inputs(dict(split=split), 8, 1, {})

    def test_hdr_channelwise(self):
        """Check that hdr channelwise."""
        t = np.array([[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]])
        raw = np.array([[[6.0, 1.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]]])
        stats, m = hdr(raw, t)
        self.assertEqual((stats["target_over_n"], stats["input_only_n"]), (1, 1))
        self.assertAlmostEqual(stats["removed_pct"] * 2, stats["ref_energy_over_pct"])
        self.assertAlmostEqual(hdr_errors(raw - t, m)["both_over_rgb_rmse"], np.sqrt(5 / 3))
        self.assertIsNone(hdr_errors(raw - t, m)["target_only_rgb_rmse"])
        self.assertIsNone(hdr(raw, t * 0)[0]["removed_pct"])
