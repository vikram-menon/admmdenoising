"""Synthetic E13 transfer and selection checks. No historical outcomes required."""

import tempfile
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path

from admmdenoising.studies.intermediate_training.data import sha256
from admmdenoising.studies.penalty_tuning.design import CFG, DEV, GRID, ORDER, SEEDS, SETTINGS
from admmdenoising.studies.penalty_tuning.lock import require_digest
from admmdenoising.studies.penalty_tuning.roles import cache, independently_check, plan_roles
from admmdenoising.studies.penalty_tuning.select import (
    choose,
    independent,
    selections,
    verify_exclusion,
)


def fixture():
    """Build a complete development grid whose individual rows can be perturbed."""
    for a, p, n, i, s in product(SETTINGS, range(10), (8, 32), (1, 2, 3), SEEDS):
        r = a[2:]
        q = 1.0 if a == "O" else (float(r) - 0.3) ** 2 + (0.2 if p else 0)
        yield dict(
            split=DEV,
            arm=a,
            reference="mean",
            status="ok",
            distribution="mixed",
            conditioning="spatial",
            case=f"p{p}/{n:02d}spp-r{i}",
            parent=f"p{p}",
            spp=str(n),
            repeat=str(i),
            training_seed=str(s),
            rho=r,
            step="1" if a == "O" else "8",
            q=q,
        )


class SelectionTests(unittest.TestCase):
    """Exercise the optimization grid, eligibility checks and exclusion rules."""

    def test_grid(self):
        """Require the registered original and dense sets of penalty centers."""
        self.assertEqual(
            GRID, "0.03125 0.0625 0.125 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.75".split()
        )
        self.assertEqual(ORDER, "0.4 0.35 0.45 0.3 0.25 0.55 0.6 0.2 0.0625 0.03125".split())
        self.assertEqual(len(SETTINGS), 40)
        self.assertEqual(CFG["bootstrap_seed"], 74013)

    def test_numeric_ties_and_tolerance(self):
        """Break near-ties in numeric penalty order within the declared tolerance."""
        values = {"10": 0.1, "2": 0.10000009, "1": 0.10000011}
        r = choose(values, list(values))
        self.assertEqual(r["rho"], "2")
        self.assertEqual(r["ties"], ["2", "10"])
        self.assertFalse(r["lower"] or r["upper"])

    def test_missing_center(self):
        """Reject an incomplete penalty grid before ranking."""
        with self.assertRaises(ValueError):
            choose({"0.5": 0.4}, GRID)
        with self.assertRaises(ValueError):
            selections(list(fixture())[:-1])

    def test_foreign_even_when_reference_would_be_ignored(self):
        """Reject a foreign split even in rows outside the selection reference."""
        rows = list(fixture())
        for split in ("test-v2", "audit-v2"):
            with self.assertRaises(ValueError):
                selections(rows + [dict(rows[0], split=split, reference="B")])

    def test_duplicate_case(self):
        """Prevent duplicate observations from changing a setting's weight."""
        rows = list(fixture())
        with self.assertRaises(ValueError):
            selections(rows + [rows[0]])

    def test_full_exclusion(self):
        """Remove all observations of the withheld scene before refitting."""
        rows = list(fixture())
        result = selections(rows)
        self.assertEqual(independent(rows, result)["decisions"], 84)
        # Give p0 enough influence to change the full-data winner. Its own leave-out fold must
        # still produce exactly the previous decision.
        for r in rows:
            if r["parent"] == "p0" and r["rho"] != "0.75":
                r["q"] = 1e4
        changed = selections(rows)
        self.assertEqual(changed["grids"]["dense"]["full"]["decisions"]["S"]["rho"], "0.75")
        for name in ("dense", "original"):
            a, b = [v["grids"][name]["folds"]["p0"] for v in (result, changed)]
            self.assertEqual(a, b)
            self.assertEqual(a["observations_per_setting"], 162)
        with self.assertRaises(ValueError):
            verify_exclusion(list(range(10)), list(range(9)), 0)
        changed["grids"]["dense"]["folds"]["p0"]["included"][0] = "p0"
        with self.assertRaises(ValueError):
            independent(rows, changed)


class TransferTests(unittest.TestCase):
    """Check the transfer allowlist and reuse of historical controls."""

    def test_cache_cases(self):
        """Distinguish cache hits from settings requiring fresh predictions."""
        for s, p, n in [
            ("0.5", "0.5", 0),
            ("0.5", "0.4", 360),
            ("0.3", "0.5", 720),
            ("0.3", "0.3", 720),
            ("0.4", "0.3", 1080),
        ]:
            plan = plan_roles(s, p)
            independently_check(plan, s, p)
            self.assertEqual(plan["expected"]["with_E11"]["new"], n)
            self.assertEqual(plan["expected"]["without_E11"]["new"], 720 if s == p else 1080)

    def test_partial_cache_only_requested_identities(self):
        """Reuse only requested settings when the cache is incomplete."""
        self.assertEqual(
            cache(["O", "S@0.5", "P@0.5"], {"P@0.5", "O", "F@0.5"})["compute"], ["S@0.5"]
        )
        self.assertEqual(cache(["O", "S@0.45", "P@0.45"], {"S@0.45", "P@0.45"})["new"], 720)

    def test_equal_alias(self):
        """Collapse roles that resolve to the same penalty setting."""
        for x in GRID:
            plan = plan_roles(x, x)
            self.assertEqual(plan["roles"]["P(S)"], plan["roles"]["P(P)"])
            self.assertEqual(len(plan["jobs"]), 9)
            first, second, identity = plan["comparisons"][:3]
            self.assertEqual(first["unique"], second["unique"])
            self.assertIsNone(identity["unique"])

    def test_unlisted_job(self):
        """Reject a prediction request outside the frozen role list."""
        for bad in ("0.50", "0.333", "1", "0.8"):
            with self.assertRaises(ValueError):
                plan_roles("0.5", bad)
        for field in ("settings", "jobs", "comparisons"):
            plan = deepcopy(plan_roles("0.4", "0.5"))
            plan[field].append("F@0.4")
            with self.assertRaises(ValueError):
                independently_check(plan, "0.4", "0.5")

    def test_reject_unsanctioned_pair(self):
        """Disallow a comparison that was never authorized for transfer."""
        spec = plan_roles("0.4", "0.5")
        spec["jobs"][3]["arm"] = "F@0.4"
        with self.assertRaises(ValueError):
            independently_check(spec, "0.4", "0.5")

    def test_premature_or_modified_freeze(self):
        """Fail before test access if the lock is absent or altered."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "transfer-lock.json"
            with self.assertRaises(ValueError):
                require_digest(p)
            p.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                require_digest(p)
            p.with_suffix(".sha256").write_text(sha256(p))
            self.assertEqual(require_digest(p), sha256(p))
            p.write_bytes(b"edited")
            with self.assertRaises(ValueError):
                require_digest(p)
