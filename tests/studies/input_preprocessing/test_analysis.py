"""Cross-check preprocessing metrics with independent formulas and hand-built pairs."""

import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.studies.input_preprocessing.methods import adaptive_gmon
from admmdenoising.studies.input_preprocessing.report import (
    pair_cases,
    sensitivity,
    summarize_pairs,
)
from admmdenoising.studies.input_preprocessing.score import Evaluation


class AuditE04(unittest.TestCase):
    """Verify estimator arithmetic and the populations used in scoring."""

    def test_adaptive_against_independent_pairwise_gini(self):
        """Compare the adaptive estimator with an explicit pairwise Gini calculation."""
        for n in (8, 32):
            x = np.random.default_rng(n).exponential(size=(n, 3, 4, 3)).astype(np.float32)
            x[-1, 0, 0] = [1000, 0, 1]
            y, g, c = adaptive_gmon(x, 5)
            for loc in np.ndindex(y.shape):
                groups = [[] for _ in range(5)]
                for j, sample in enumerate(x):
                    groups[j % 5].append(float(sample[loc]))
                means = sorted(sum(a) / len(a) for a in groups)
                # Sum unordered pairs directly as a check on the faster
                # rank-based Gini formula in the estimator.
                inequality = sum(abs(a - b) for a, b in combinations(means, 2)) / (5 * sum(means))
                trim = int(inequality * 2)
                self.assertAlmostEqual(g[loc], inequality, places=13)
                self.assertEqual(c[loc], trim)
                self.assertAlmostEqual(y[loc], np.mean(means[trim : 5 - trim]), places=13)

    def test_paired_denominators_and_flips(self):
        """Keep matched denominators and detect direction reversals between references."""
        rows = []
        for i in range(12):
            for ref in ("A", "B", "mean-AB"):
                for method in ("a", "b"):
                    value = 1 if method == "b" else (0.75 if ref != "B" else 1.1)
                    rows.append(
                        dict(
                            split="legacy",
                            reference=ref,
                            case=str(i),
                            repeat=i % 3 + 1,
                            method=method,
                            parent_scene=str(i // 6),
                            spp=(8, 32)[i // 3 % 2],
                            input_sha256=i,
                            reference_sha256=ref,
                            raw_rgb_rmse=1,
                            zero_raw_error=False,
                            q=value,
                            rgb_rmse=value,
                            dim_rmse=value,
                            highlight_rmse=value,
                            dim_gradient_rmse=value,
                            bias=0,
                            total_s=0,
                            bright_outliers=0,
                            new_positive=0,
                            new_negative=0,
                            lost_highlights=0,
                        )
                    )
        pairs = list(pair_cases(rows, [("a", "b")]))
        effects = list(summarize_pairs(pairs, 1e-7))
        self.assertEqual(len(effects), 27)
        self.assertEqual(effects[0]["wins"], 12)
        self.assertEqual(effects[0]["gain_pct_q"], 25)
        self.assertTrue(all(r["sign_flip_q"] for r in sensitivity(effects, 1e-7)))
        rows[0]["input_sha256"] = "unmatched"
        with self.assertRaises(AssertionError):
            list(pair_cases(rows, [("a", "b")]))

    def test_original_denominator_and_lost_highlight(self):
        """Base relative error and lost highlights on the original noisy observation."""
        fixed = read_json(Path("configs/pilot/frozen_ffdnet.json"))["ffdnet"]["fixed"]
        ref = np.ones((8, 8, 3), float)
        ref[0, 0] = 3
        raw = ref.astype(np.float32)
        raw[1, 1] = 9
        metric = Evaluation(ref, {"beauty": raw, "samples": np.stack([raw, raw])}, fixed)
        test = np.zeros_like(ref)
        got = metric.measure(test)
        self.assertAlmostEqual(got["q"], np.linalg.norm(test - ref) / np.linalg.norm(raw - ref))
        self.assertEqual(got["lost_highlights"], 1)
        self.assertEqual(got["overshoot"], 1)
        self.assertAlmostEqual(metric.measure(raw)["q"], 1)
        zero = Evaluation(ref, {"beauty": ref, "samples": np.stack([raw, raw])}, fixed)
        self.assertIsNone(zero.measure(test)["q"])
