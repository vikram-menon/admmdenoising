"""E03 diagnostic separation, eligible controls, selection and reporting."""

import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.core.weights import penalty_map
from admmdenoising.studies.sample_statistics.analysis import METRICS, contrasts, shuffles
from admmdenoising.studies.sample_statistics.design import design
from admmdenoising.studies.sample_statistics.lock import balanced, choices, ranking
from admmdenoising.studies.sample_statistics.maps import scale
from admmdenoising.studies.sample_statistics.oracle import oracle_maps


class E03AnalysisTests(unittest.TestCase):
    """Check which estimators can enter selection and how their controls are scored."""

    def setUp(self):
        """Load the protocol and estimator definitions shared by the synthetic comparisons."""
        self.cfg = read_json(Path("configs/protocols/sample_statistics.json"))
        self.est = read_json(Path(self.cfg["estimator_config"]))
        self.plan = dict(config=self.cfg, estimators=self.est)

    def test_matched_pairs_and_oracle_namespace(self):
        """Require reference-derived map sources to appear only in oracle comparisons."""
        selected = {sid: {"winner": "w0.5-c0.25", "alpha_w": 0.5} for sid in self.est["settings"]}
        for split in ("development", "legacy"):
            groups = defaultdict(dict)
            for section, sid, name, c, w, k, source in design(self.plan, split, selected):
                self.assertEqual(bool(source), section == "oracle")
                if source:
                    self.assertEqual(split, "legacy")
                    self.assertIn(source, ("A", "B"))
                group = groups[section, sid, source]
                self.assertNotIn(name, group)
                group[name] = dict.fromkeys(METRICS, 0.0)
            for (section, sid, source), table in groups.items():
                if section == "oracle":
                    self.assertEqual(len(table), 29)
                if section == "strength" and split == "legacy":
                    self.assertTrue(
                        {"w0.5-c0.25", "w0.5-c0", "w0-c0.25", "w0.9-c0.25"} <= set(table)
                    )
                shuffles(table, section)
                for method in table:
                    self.assertTrue(set(contrasts(section, method)) <= set(table))

    def test_cross_reference_scores_and_rank_histograms(self):
        """Check cross-reference scoring and exact donor histograms for rank controls."""
        y = np.arange(12, dtype=np.float32).reshape(3, 4, 1) * np.ones((1, 1, 3), np.float32)
        d = np.ones_like(y) * 2
        fire = penalty_map(scale(y[..., 0].astype(float)), 0.75, 0.9)
        data, weights = oracle_maps(y, d, np.zeros_like(y), 0.75, fire, range(12026, 12031))
        np.testing.assert_equal(data["raw-advantage"], np.maximum(y[..., 0] - 2, 0))
        for prefix in ("rank-", "reverse-"):
            w = weights[prefix + "raw-error"][0]
            np.testing.assert_array_equal(np.sort(w, axis=None), np.sort(fire, axis=None))
            self.assertEqual(w[0, 0] < w[-1, -1], prefix == "rank-")
        self.assertEqual(len(weights), 18)
        target = y.copy()
        after, _ = oracle_maps(y, d, target, 0.75, fire, range(12026, 12031))
        self.assertFalse(after["raw-advantage"].any())
        np.testing.assert_equal(y, target)

    def test_eligibility_and_numerical_tie_rule(self):
        """Exclude ineligible methods before applying the numerical tie rule."""
        names = {job[2] for job in design(self.plan, "development") if job[0] == "estimators"}
        stats = {n: dict(q=0.3, seconds=0.2, calls=3) for n in names}
        # Give ineligible controls better scores than any selectable estimator. Only an explicit
        # eligibility check can keep them out of the ranking.
        for n in (
            "direct",
            "split-advantage",
            "rank-dark-deficit",
            "shuffle-12026",
            "sparse-mean-5",
            "relative-variance",
        ):
            stats[n]["q"] = 0.05
        stats["sparse-one-sided-10"]["q"] = 0.2
        stats["ess"].update(q=0.2 + 1e-8, seconds=0.3)
        results = choices(stats, self.est)
        self.assertEqual(results["winner"], "sparse-one-sided-10")
        self.assertEqual(len(results["rank"]), 11)
        stats["ess"]["calls"] = 2
        self.assertEqual(ranking(results["rank"], stats)[0], "ess")
        grid = [
            dict(layout=layout, spp=spp, q=layout + spp)
            for layout in range(3)
            for spp in (8, 32)
            for _ in range(3)
        ]
        self.assertEqual(balanced(grid, "q"), 21)
        with self.assertRaises(AssertionError):
            balanced(grid[:-1], "q")


if __name__ == "__main__":
    unittest.main()
