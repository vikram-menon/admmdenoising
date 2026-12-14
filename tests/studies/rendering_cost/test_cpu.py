"""Offline tests of the CPU-only timing contracts. No experimental measurements."""

import unittest
from pathlib import Path

import numpy as np

from admmdenoising.studies.rendering_cost.cpu_analysis import (
    REFS,
    TIE,
    contrasts,
    costs,
    extra_spp,
    pair_tables,
    sensitivity,
    sign,
    summaries,
)
from admmdenoising.studies.rendering_cost.cpu_forecast import choose
from admmdenoising.studies.rendering_cost.cpu_plan import (
    DESIGN,
    PARENTS,
    REPS,
    SCORES,
    TIMES,
    C,
    design_draws,
    keys_for,
    load_original,
    read_json,
    registry,
    schedule,
)


class Contracts(unittest.TestCase):
    """Check the CPU measurement schedule and cost analysis without timing hardware."""

    @classmethod
    def setUpClass(cls):
        """Load the method roster and registered CPU design once for the test class."""
        cls.methods = registry()
        cls.spec = read_json(DESIGN)

    def test_tiers(self):
        """Verify control coverage, call counts and backend settings at every workload tier."""
        for idx, (n, controls) in enumerate(
            ((8, 1), (14, 2), (17, 3), (19, 4), (21, 5), (23, 5)), 1
        ):
            keys = keys_for(self.methods, idx)
            self.assertEqual(len(keys), n + controls)
            self.assertEqual(sum(self.methods[k]["role"] == "control" for k in keys), controls)
            self.assertEqual(len(schedule(self.methods)) * len(keys) * 3, (n + controls) * 90)
        self.assertEqual(sum(m["step"] for m in self.methods.values()) * 90, 6660)
        for m in self.methods.values():
            self.assertEqual(m["guides"], m["model"] == "oidn")
            if m["model"] == "frozen":
                self.assertEqual(m["sigma_255"], 10)
            if m["step"] > 1:
                self.assertEqual(m["rho"], 0.75 if m["model"] == "frozen" else 0.25)
                self.assertEqual(m["mode"], "native" if m["role"] == "control" else "stack")
        self.assertTrue(
            all(b.removesuffix("#first") in self.methods for _, a, b in contrasts(self.methods))
        )

    def test_draws(self):
        """Keep independent draws disjoint while matching seeds across eligible methods."""
        plan = design_draws()
        self.assertEqual(plan, self.spec["draws"])
        values = [x for v in plan.values() for x in v]
        self.assertEqual(len(set(values)), len(values))
        self.assertTrue(24000000 <= min(values) <= max(values) < 30000000)
        for p in PARENTS:
            for r in REPS:
                self.assertEqual(len(plan[f"{p}/{r}/32/stack"]), 32)
                self.assertEqual(len(plan[f"{p}/{r}/8/native"]), 1)
        old, spec, _ = load_original()
        self.assertFalse(
            set(
                x
                for draws in old["seeds"].values()
                for m in draws.values()
                for ids in m.values()
                for x in ids
            ).intersection(values)
        )
        self.assertTrue(all(s["split"] == "audit-v2" for s in spec["recipes"].values()))

    def test_order(self):
        """Check reproducible scheduling of the interleaved measurement blocks."""
        b = schedule(self.methods)
        self.assertEqual(b, self.spec["blocks"])
        self.assertEqual(len(b), 30)
        self.assertEqual(
            {(x["parent"], x["repeat"]) for x in b}, {(p, i) for p in PARENTS for i in REPS}
        )
        for block in b:
            self.assertEqual(len(block["rounds"]), 3)
            for row in block["rounds"]:
                self.assertEqual(sorted(row), sorted(self.methods))
            self.assertNotEqual(block["rounds"][0], block["rounds"][1])

    def test_tier_forecast(self):
        """Reduce the selected workload as the remaining time shrinks."""
        # Give every job unit cost to isolate the effect of the
        # two time limits on the selected tier.
        costs = {p: {k: 1.0 for k in self.methods} for p in PARENTS}
        state = dict(
            free_gib=50.0, target_remaining_s=20000.0, stop_measurements_remaining_s=21000.0
        )

        def decision():
            """Apply the unchanged cost model to the current synthetic clock state."""
            return choose(self.spec, costs, 0.1, self.spec["blocks"], state=state)["level"]

        self.assertEqual(decision(), 6)
        state["target_remaining_s"] = 1600.0
        self.assertEqual(decision(), 3)
        state["stop_measurements_remaining_s"] = 2800.0
        self.assertEqual(decision(), 2)
        state["stop_measurements_remaining_s"] = 2000.0
        self.assertEqual(decision(), 1)
        state["stop_measurements_remaining_s"] = 700.0
        self.assertEqual(decision(), 0)

    def synthetic(self):
        """Generate matched timing, quality and direct-control records for six methods."""
        keys = [
            "raw@8",
            "raw@16",
            "frozen/single@8",
            "frozen/k2/firefly@8",
            "frozen/k2/scalar@8",
            "frozen/k2/batched@8",
        ]
        methods = {k: self.methods[k] for k in keys}
        times = [0.1, 0.2, 0.13, 0.19, 0.18, 0.16]
        errs = [1, 0.71, 0.59, 0.45, 0.51, 0.52]
        rows, first, timing = [], [], []
        for ref in REFS:
            for i, p in enumerate(PARENTS):
                for r in REPS:
                    for k, t, e in zip(keys, times, errs, strict=True):
                        y = ("native" if "batched" in k or "k2" not in k else "stack") + str(r)
                        a = dict(
                            key=k,
                            parent=p,
                            family=p,
                            repeat=r,
                            input_sha256=y,
                            prediction_sha256=k,
                            reference=ref,
                        )
                        row = dict(
                            a,
                            **{m: e + i * 0.01 for m in SCORES},
                            **{m: t + [0, 0.01, 1][r - 1] for m in TIMES},
                        )
                        rows.append(row)
                        if methods[k]["step"] > 1:
                            first.append(dict(a, source=k, **{m: 0.60 + i * 0.01 for m in SCORES}))
                        if ref == "mean":
                            timing.extend(
                                dict(key=k, parent=p, repeat=r, total_s=row["total_s"])
                                for _ in REPS
                            )
        return methods, rows, first, timing

    def test_equal_parent_and_budget(self):
        """Give each parent equal weight when comparing time budgets."""
        methods, rows, first, timing = self.synthetic()
        d = summaries(rows, methods)
        self.assertAlmostEqual(d["mean", "ALL", "raw@16"]["total_s"], 0.21)
        self.assertAlmostEqual(d["mean", "ALL", "frozen/k2/firefly@8"]["rgb_rmse"], 0.495)
        front, eq, budgets, summary, winners = costs(d, methods)
        self.assertEqual(len(summary), len(methods) * 3)
        self.assertEqual(len([r for r in winners if not r["available"]]), 3 * 11 * 5)
        self.assertEqual(next(r for r in winners if r["available"])["best"], "frozen/k2/firefly@8")
        self.assertEqual(next(r for r in summary if r["candidate"] == "raw@16")["both_count"], 0)
        self.assertTrue(all(r["candidate"] != r["fastest_key"] for r in eq))
        self.assertTrue(all(r["qualifier_speedup_x"] is None for r in eq if r["unreachable"]))
        self.assertEqual(
            next(r for r in summary if r["candidate"] == "frozen/k2/firefly@8")["both_count"], 10
        )
        result, by_key = extra_spp(d, methods, timing)
        selected = next(x for x in by_key if x["key"] == "frozen/k2/firefly@8")
        self.assertAlmostEqual(selected["stable_median"], 4.8)
        d["mean", PARENTS[0], "raw@16"]["total_s"] = 0.09
        unstable = extra_spp(d, methods, timing)[0][0]
        self.assertFalse(unstable["stable"])
        self.assertIsNone(unstable["estimated_extra_spp"])

    def test_paired_and_missing(self):
        """Check case pairing and the treatment of unavailable alternatives."""
        methods, rows, first, _ = self.synthetic()
        records, groups, effects = pair_tables(rows, first, methods)
        effect = next(e for e in effects if e["contrast"] == "weight" and e["metric"] == "q")
        self.assertEqual(effect["observations"], 30)
        self.assertEqual(effect["wins"], 10)
        self.assertAlmostEqual(effect["lo"], -0.06)
        self.assertAlmostEqual(effect["hi"], -0.06)
        self.assertTrue(all("total_s_a" not in r for r in records if r["contrast"] == "iteration"))
        self.assertFalse(any(r["reversal"] for r in sensitivity(effects)))
        self.assertEqual([sign(x) for x in (-1, -TIE, 0, TIE, 1)], [-1, 0, 0, 0, 1])
        with self.assertRaises(AssertionError):
            summaries(rows[:-1], methods)


if __name__ == "__main__":
    unittest.main()
