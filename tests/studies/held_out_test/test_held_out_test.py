"""E10 regression checks. Test-v2 is represented by metadata only."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from admmdenoising.studies.bright_dark_errors.metrics import Reference
from admmdenoising.studies.held_out_test import data as data
from admmdenoising.studies.held_out_test.gpu import design
from admmdenoising.studies.held_out_test.infer import predict, stage_of
from admmdenoising.studies.held_out_test.score import independent
from admmdenoising.studies.held_out_test.select import choose, registry
from admmdenoising.studies.held_out_test.stats import (
    ENDPOINTS,
    EPS,
    KEEP,
    contrasts,
    effect,
    exact,
    holm,
    reduce,
    summary,
    vector,
)
from admmdenoising.studies.held_out_test.timing import KEYS, budget, summarize


class Gates(unittest.TestCase):
    """Verify the preconditions for evaluation and development-only selection."""

    def test_reject_lock_missing_or_tampered(self):
        """Reject missing locks and locks whose recorded content has changed."""
        with tempfile.TemporaryDirectory() as q:
            p = Path(q) / "plan"
            h = Path(q) / "sha"
            with (
                patch.object(data, "LOCK_SHA", h),
                patch.object(data, "PLAN", p),
                patch.object(np, "load", side_effect=RuntimeError),
            ):
                with self.assertRaises(FileNotFoundError):
                    data.Reader(data.TEST)
                p.write_text("{}")
                h.write_text("a" * 64)
                with self.assertRaises(AssertionError):
                    data.Reader(data.TEST)

    def test_foreign_case_and_reference_denied(self):
        """Refuse unknown observations and unregistered reference streams."""
        d = data.Reader(data.AUDIT)
        with patch.object(np, "load", side_effect=RuntimeError):
            for e in (dict(d.cases[0], split=data.TEST), dict(d.cases[0], spp=31)):
                with self.assertRaises(AssertionError):
                    d.load(e)
        with self.assertRaises(AssertionError):
            predict(None, {"beauty": None, "reference": None}, [])
        with self.assertRaises(AssertionError):
            data.Reader("train-v2")

    def test_exact_registry_and_no_supplement(self):
        """Check the registered methods and exclude supplementary settings."""
        r = registry("e02/oidn/short/firefly")
        self.assertEqual(len(r), 38)
        self.assertEqual(len(registry("mixed-spatial/firefly")), 37)
        stages = [stage_of(v) for v in r]
        self.assertEqual(
            [stages.count(x) for x in ("core", "direct", "trained", "remaining", "optix")],
            [7, 3, 24, 3, 1],
        )
        for g in data.C["groups"]:
            v = [m for m in r if m["group"] == g + "/firefly"]
            self.assertEqual({m["training_seed"] for m in v}, set(data.SEEDS))
            self.assertTrue(
                all(
                    (m["sigma_255"], m["step"], m["rho"], m["alpha"]) == (15, 8, 1.0, 0.9)
                    for m in v
                )
            )
        self.assertTrue(all(m["uses_reference"] is False for m in r))
        pairs = contrasts("e02/oidn/short/firefly")
        self.assertEqual(set(pairs) & set("abcdef"), set("abcdf"))
        self.assertEqual(pairs["d"], ("e02/oidn/short/firefly", "oidn/single"))

    def test_selection_and_incomplete_pool(self):
        """Use the runtime tie-break only on the complete eight-candidate pool."""
        options = [
            dict(
                id=str(i),
                backend="cpu",
                model="m",
                cases=60,
                parents=10,
                q=0.3 + i * 1.0e-8,
                calls=4 if i == 0 else 2,
                time_s=1 / (i + 1),
            )
            for i in range(8)
        ]
        self.assertEqual(choose(options), "7")
        with self.assertRaises(AssertionError):
            choose(options[:-1])
        options[0]["cases"] = 59
        with self.assertRaises(AssertionError):
            choose(options)


class Statistics(unittest.TestCase):
    """Validate uncertainty estimates and reductions against direct calculations."""

    def test_sign_flip(self):
        """Compare the exact sign test with enumeration and include both equal tails."""
        d = np.array([0.1, 0.3, -0.07, 0.02, -0.03])
        reference = np.mean(
            [abs(d @ s) >= abs(d.sum()) - 1e-14 for s in product([-1, 1], repeat=len(d))]
        )
        self.assertEqual(reference, exact(d))
        # Only the two constant sign assignments attain the maximum absolute sum.
        self.assertEqual(exact(np.ones(20)), 2 / 2**20)
        self.assertEqual(exact(np.zeros(20)), 1)

    def test_holm_six(self):
        """Keep all six secondary endpoints in the Holm adjustment."""
        x = holm(dict(a=0.01, b=0.005, c=0.03, d=0.02, e=1, f=0.1))
        self.assertEqual(x, dict(a=0.05, b=0.03, c=0.09, d=0.08, e=1, f=0.2))

    def test_equal_reduction_and_totals(self):
        """Give budgets equal weight and sum event counts after averaging fits."""
        arr = np.ones((3, 3, 120, len(KEEP)))
        arr[1] *= 2
        arr[2] *= 6
        for s in ("pos", "neg"):
            arr[..., KEEP.index("output_" + s)] *= 2
        v = vector(arr, "mean", "all")
        v[3:6, 0] = 6
        z = reduce(v, "both")
        self.assertEqual(z[0, 0], 4.5)
        self.assertEqual(reduce(v, "32")[0, 0], 6)
        self.assertEqual(summary(z)["output_pos"], 720)
        self.assertEqual(summary(z)["eligible_highlights"], 360)
        v[0, 0] = np.nan
        self.assertEqual(reduce(v, "both")[0, 0], 4.5)
        self.assertTrue(np.all(vector(arr, "mean", "62027")[:, 0] == 2))

    def test_interval_and_wins(self):
        """Check paired percentile limits and scene win counts."""
        x = effect([1, 1 + EPS * 0.5, 2], [2, 1, 1], ["a", "b", "c"])
        self.assertEqual([x[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(x["worst_parent"], "c")
        z = effect([1] * 20, [2] * 20, list(range(20)))
        self.assertEqual([z[k] for k in ("lower", "upper", "gain_pct")], [-1, -1, 50])

    def test_independent_regions(self):
        """Cross-check regional scores against an independent pixel calculation."""
        rng = np.random.default_rng(72)
        t = rng.random((28, 29, 3))
        y = t + rng.normal(0, 0.32, t.shape)
        z = t + rng.normal(0, 0.34, t.shape)
        tr, s = Reference(y, t).score(z)
        for k, v in independent(y, z, t).items():
            self.assertAlmostEqual(v, {**tr, **s}[k], places=10)
        for sign in ("pos", "neg"):
            self.assertEqual(tr["output_" + sign], tr["persistent_" + sign] + tr["new_" + sign])


class Replay(unittest.TestCase):
    """Check the timing design and its joint time and quality criterion."""

    def test_design_is_metadata_only(self):
        """Construct the timing schedule without reading any evaluation images."""
        base = Path("assets/data/renders/v2")
        if not base.exists():
            base = Path("data/renders/v2")
        if not base.exists():
            self.skipTest("Extract the assets archive to check the scene meshes")
        with (
            patch.object(np, "load", side_effect=RuntimeError),
            patch("admmdenoising.studies.held_out_test.gpu.ROOT", base),
        ):
            d = design(data.TEST)
        self.assertEqual(len(d["blocks"]), 10)
        self.assertEqual(sum(len(b["jobs"]) for b in d["blocks"]), 540)
        self.assertEqual(set(d["methods"]), set(KEYS))
        for b in d["blocks"]:
            self.assertEqual(len(set(map(tuple, b["jobs"]))), 54)
            self.assertEqual([v[2] for v in b["jobs"]], [1] * 18 + [2] * 18 + [3] * 18)
        self.assertFalse(any("k2" in k for k in d["methods"]))

    def test_no_mean_time_shortcut(self):
        """Require both time and error to meet the anchor in the same comparison."""
        a = dict(total_s=0.1, render_s=0.08, non_render_s=0.02, rgb_rmse=0.01)
        self.assertEqual(budget(a, a)["joint_miss"], 0)
        b = budget(dict(a, total_s=0.11, rgb_rmse=0.005), a)
        self.assertEqual((b["time_miss"], b["error_miss"], b["joint_miss"]), (1, 0, 1))
        self.assertEqual(budget(dict(a, total_s=0.08, rgb_rmse=0.02), a)["joint_miss"], 1)

    def test_anchor_and_drift_aggregation(self):
        """Separate repeated timing medians, anchor comparisons and drift."""
        from admmdenoising.studies.held_out_test.timing import TIMES

        ts = []
        scores = []
        for k in KEYS:
            for r in (1, 2, 3):
                meta = dict(parent="P", family="F", key=k, repeat=r)
                for j in (1, 2, 3):
                    ts.append(
                        dict(**meta, rep=j, order=j, **{n: j + (9 if r == 1 else 0) for n in TIMES})
                    )
                for ref in data.REFS:
                    scores.append(dict(**meta, reference=ref, rgb_rmse=float(r)))
        x = summarize(ts, scores)
        self.assertEqual(len(x["anchors"]), 3)
        self.assertEqual(x["summary"][0]["total_s"], 2.0)
        self.assertEqual(x["drift"][0]["drift_render_s"], 2.0)
        self.assertEqual(x["summary"][0]["rgb_rmse"], 2.0)
        self.assertEqual(x["summary"][0]["joint_miss"], 0)
