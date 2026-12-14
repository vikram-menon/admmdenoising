"""Independent reconstruction from CSV keys using explicit groups and indexed bootstrap draws."""

import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    immutable,
    read_json,
    read_rows,
    sha256,
    verify,
)
from admmdenoising.studies.intermediate_training.data import close as close

from .design import (
    CFG,
    DEV,
    OUT,
    REFS,
    ROLES,
    SEEDS,
    TEST,
    XFER,
    checked_run,
    comparisons,
    gate,
    guarded,
    verify_files,
)
from .stats import MAIN, TOTAL


def replica(k):
    """Expand an aggregate map control into its individual realizations."""
    if k == "shift":
        return ["shift-0-64", "shift-64-0", "shift-64-64"]
    if k in ("smooth", "shuffle"):
        return [f"{k}-{i}" for i in (12026, 12027, 12028)]
    return [k]


def replay(split):
    """Reconstruct paired scene estimates and intervals directly from the exported cases."""
    folder = OUT / split
    approval = read_json(folder / "analysis.json")
    verify_files(approval["files"])
    verify(folder / "coverage.json", approval["coverage"])
    verify_files(read_json(folder / "coverage.json")["files"])
    metrics = ["q", "rgb_rmse"] + MAIN
    values, lookup = {}, {}
    for row in read_rows(folder / "per-case.csv.gz"):
        sample = row["case"], int(row["training_seed"])
        key = row["reference"], row["conditioning"], row["arm"], sample
        check(key not in values and int(row["training_seed"]) in SEEDS, "Repeated prediction")
        v = np.array([float(row[m]) for m in metrics])
        check(abs(v[1] / float(row["raw_rgb_rmse"]) - v[0]) <= 1e-9, "Per-case denominator")
        values[key] = v
        lookup[sample] = row["parent"], int(row["spp"])
    parents = sorted({p for p, _ in lookup.values()})
    n = len(parents)
    check(n == CFG["expected"][split]["parents"] and len(lookup) == n * 18, "Support")
    samples = sorted(lookup)
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        groups[lookup[s]].append(i)
    check(len(groups) == n * 2 and all(len(v) == 9 for v in groups.values()), "SPP support")
    draws = np.random.default_rng(74012).choice(n, (10000, n), replace=True)

    def main_rows(name):
        """Select pooled budgets and mean training scores for the independent replay."""
        out = {}
        for row in read_rows(folder / name):
            if row["spp"] == "both" and row["training_seed"] == "mean":
                index = row["contrast"], row["reference"]
                check(index not in out, index)
                out[index] = row
        return out

    eff = main_rows("effects.csv")
    region = main_rows("regional.csv")
    effects = {}
    paired = defaultdict(dict)
    for r in read_rows(folder / "paired.csv.gz"):
        k = r["case"], int(r["training_seed"])
        dest = paired[r["contrast"], r["reference"]]
        check(k not in dest, "Duplicate fit pair")
        dest[k] = [float(r[m + "_delta"]) for m in metrics]
    errors = Counter()
    partial = defaultdict(int)
    count = 0
    for g, a, b in comparisons(split):
        for ref in ("mean", "A", "B"):
            key = "/".join((g, a, b)), ref
            er, rr = eff[key], region[key]
            check(set(paired[key]) == set(samples) and int(er["pairs"]) == n * 18, key)

            def resolve(k):
                """Gather the required realizations and combine their matched case scores."""
                realizations = replica(k)
                # Average the shifted or shuffled realizations within a case before pooling across
                # scenes. Multiple controls still share a single noisy observation.
                units = np.array(
                    [
                        sum(values[ref, g, t, s] for t in realizations) / len(realizations)
                        for s in samples
                    ]
                )
                cells = np.array(
                    [np.mean(units[groups[p, spp]], axis=0) for p in parents for spp in (8, 32)]
                )
                pv = 0.5 * (cells[::2] + cells[1::2])
                # For counts, one sum over distinct renders per parent after averaging fits.
                pv[:, [j for j, m in enumerate(metrics) if m in TOTAL]] *= 6
                return units, pv

            x, xc = resolve(a)
            y, yc = resolve(b)
            diff = x - y
            worst = float(np.abs(diff - np.array([paired[key][s] for s in samples])).max())
            check(worst <= 1e-9, (key, "paired"))
            errors["paired"] = max(errors["paired"], worst)
            for j, name in enumerate(["q", "e"]):
                ca, ba = xc[:, j], yc[:, j]
                point = {
                    name + "_candidate": ca.mean(),
                    name + "_baseline": ba.mean(),
                    name + "_delta": (ca - ba).mean(),
                    name + "_gain": 100 * (1 - ca.sum() / ba.sum()),
                }
                for field, val in point.items():
                    close(errors, field, val, er[field])
                dc, db = ca[draws].mean(1), ba[draws].mean(1)
                check(
                    np.count_nonzero(db == 0) == int(er[name + "_undefined_ratios"]),
                    "Ratio support",
                )
                for suffix, array in (("_delta", dc - db), ("_gain", 100 * (1 - dc / db))):
                    for post, value in zip(
                        ("_lo", "_hi"), np.quantile(array, [0.025, 0.975]), strict=True
                    ):
                        field = name + suffix + post
                        close(errors, field, value, er[field])
                v = ca - ba
                check(
                    int(er[name + "_wins"]) == np.sum(v < -1e-7)
                    and int(er[name + "_ties"]) == np.sum(abs(v) <= 1e-7)
                    and int(er[name + "_losses"]) == np.sum(v > 1e-7)
                    and er[name + "_worst_parent"] == parents[int(v.argmax())],
                    "Parent signs",
                )
                close(errors, name + "_worst_delta", v.max(), er[name + "_worst_delta"])
            for j, m in enumerate(MAIN, 2):
                scale = n if m in TOTAL else 1
                delta = xc[:, j] - yc[:, j]
                for suffix, val in (
                    ("candidate", xc[:, j]),
                    ("baseline", yc[:, j]),
                    ("delta", delta),
                ):
                    close(errors, "regional", val.mean() * scale, rr[m + "_" + suffix])
                low, high = np.percentile(delta[draws].mean(1) * scale, (2.5, 97.5))
                close(errors, "regional_lo", low, rr[m + "_delta_lo"])
                close(errors, "regional_hi", high, rr[m + "_delta_hi"])
            effects[key] = (xc - yc)[:, :2]
            count += n * 18
    check(set(eff) == set(effects) == set(region) == set(paired), "Contrast key coverage")
    for row in read_rows(folder / "by-parent.csv.gz"):
        if row["spp"] == "both" and row["training_seed"] == "mean":
            key = row["contrast"], row["reference"]
            d = effects[key][parents.index(row["parent"])]
            close(errors, "parent_q", d[0], row["q_delta"])
            close(errors, "parent_e", d[1], row["e_delta"])
            partial[key] += 1
    check(set(partial) == set(effects) and set(partial.values()) == {n}, "Parent ledger")
    result = dict(
        split=split,
        source=sha256(Path(__file__)),
        analysis=sha256(folder / "analysis.json"),
        case_scores=len(values),
        paired=count,
        contrasts_by_reference=len(effects),
        regional_intervals=len(effects) * len(MAIN),
        primary_intervals=4 * len(effects),
        max_discrepancy=dict(errors),
        tolerance=1e-9,
        parents=parents,
        draws=10000,
    )
    immutable(folder / "replay.json", result)
    print(
        "Rebuilt",
        split,
        len(effects),
        "contrasts by reference, max difference",
        max(errors.values()),
        flush=True,
    )


def main():
    """Run the independent comparison replay for one evaluation split."""
    (split,) = sys.argv[1:]
    checked_run()
    if split == TEST:
        gate()
    check(split in ROLES, split)
    replay(split)


if __name__ == "__main__":
    guarded(main)
