"""Numerical and alias checks on fabricated score cubes only."""

import unittest
from itertools import product

import numpy as np

from admmdenoising.studies.penalty_tuning.contrasts import TEST_LABELS, Contrasts
from admmdenoising.studies.penalty_tuning.design import DEV, REFS, SEEDS, SETTINGS, TEST
from admmdenoising.studies.penalty_tuning.figures import choose
from admmdenoising.studies.penalty_tuning.roles import plan_roles
from admmdenoising.studies.penalty_tuning.select import selections
from admmdenoising.studies.penalty_tuning.stats import METRICS, Grid, bootstrap, labeled


def rows(split, methods):
    """Generate balanced observations with a known pooled advantage and fit-dependent counts."""
    n = 10 if split == DEV else 20
    for p, spp, rep, s, ref, k in product(range(n), (8, 32), (1, 2, 3), SEEDS, REFS, methods):
        parent = f"p{p:02d}"
        row = dict.fromkeys(METRICS, 1.0)
        gain = 0.8 if k.startswith("P") else 1
        row.update(
            q=gain * (1 + p / 10 + rep / 20 + SEEDS.index(s) * 0.1),
            rgb_rmse=gain / 10,
            split=split,
            parent=parent,
            case=f"{parent}/{spp:02d}spp-r{rep}",
            family=f"f{p % 10}",
            spp=spp,
            repeat=rep,
            training_seed=s,
            reference=ref,
            arm=k,
            rho=k[2:],
            step=1 if k == "O" else 8,
            conditioning="spatial",
            distribution="mixed",
            zero_denominator="False",
            status="ok",
            prediction_sha256=parent + k + str(s),
            new_pos=SEEDS.index(s),
        )
        yield row


class Analysis(unittest.TestCase):
    """Exercise the contrast registry and scene reductions using synthetic scores."""

    def test_bootstrap_pairing(self):
        """Compare weighted scene resampling against explicit paired draws."""
        a = np.arange(10, dtype=float)
        idx = np.random.default_rng(74013).choice(10, (10000, 10))
        np.testing.assert_allclose(bootstrap(10) @ a, a[idx].mean(1), rtol=1e-13)

    def test_assignment_deduplication(self):
        """Merge aliases with identical per-scene choices and preserve identity contrasts."""
        grid = Grid(DEV, SETTINGS, rows(DEV, SETTINGS))
        sel = selections(rows(DEV, SETTINGS))
        contrasts = Contrasts(DEV, grid.parents, selection=sel)
        self.assertEqual(len(contrasts.index), 121)
        self.assertEqual(len(contrasts.unique), 81)
        self.assertEqual(contrasts.index["dense/folds/P(S)-S(S)"]["contrast"], "P(S)-S(S)")
        self.assertEqual(contrasts.index["P(P)-P(S)"]["contrast"], "identity")
        self.assertEqual(sel["grids"]["dense"]["full"]["decisions"]["S"]["rho"], "0.03125")

    def test_transfer_balanced_counts(self):
        """Keep test cases balanced when reducing fit scores and event counts."""
        for r in ("0.4", "0.5"):
            spec = plan_roles("0.4", r)
            g = Grid(TEST, spec["settings"], rows(TEST, spec["settings"]))
            pairs = Contrasts(TEST, g.parents, transfer=spec)
            self.assertEqual(list(pairs.index), TEST_LABELS)
            self.assertEqual(len(pairs.unique), 3 if r == "0.4" else 6)
            effects, reg, parents, families = g.compute(pairs)
            self.assertEqual(len(list(labeled(pairs, effects))), 18)
            self.assertEqual(effects[0]["pairs"], 360)
            self.assertAlmostEqual(effects[0]["q_gain"], 20)
            self.assertAlmostEqual(effects[0]["q_gain_lo"], 20)
            self.assertEqual(effects[0]["q_wins"], 20)
            self.assertAlmostEqual(reg[0]["new_pos_baseline"], 120)
            self.assertEqual(len({v["family"] for v in families}), 10)
            self.assertEqual(len({v["parent"] for v in parents}), 20)

    def test_balanced_seed_omission(self):
        """Refit the optimum after excluding a training seed from every scene."""
        data = list(rows(DEV, SETTINGS))
        # Give one fit a unique preference so the optimum must change when that fit is removed.
        for r in data:
            if r["training_seed"] == 62027 and r["arm"] == "P@0.25":
                r["q"] = 0.1
        d = selections(data)["grids"]["dense"]
        self.assertEqual(d["full"]["decisions"]["P"]["rho"], "0.25")
        self.assertEqual(d["omissions"]["62027"]["decisions"]["P"]["rho"], "0.03125")
        self.assertEqual(d["omissions"]["62027"]["observations_per_setting"], 120)

    def test_lower_median_and_fit_ties(self):
        """Select the lower median case and lowest-numbered equally close fit."""
        z = {
            (str(p), s, k): {"q": 1.0 + (p if k == "P" else 0)}
            for p, s, k in product(range(6), SEEDS, "PS")
        }
        panel = choose(z, "P", "S")
        self.assertEqual([r["case"] for r in panel], ["0", "2", "5"])
        self.assertTrue(all(r["training_seed"] == 62026 for r in panel))
