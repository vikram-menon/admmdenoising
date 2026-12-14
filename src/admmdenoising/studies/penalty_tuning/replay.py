"""Rebuild assignments, effects and bootstrap intervals directly from fit-level CSV rows."""

import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from admmdenoising.studies.intermediate_training.data import (
    check,
    immutable,
    read_json,
    read_rows,
    sha256,
    verify,
)
from admmdenoising.studies.intermediate_training.data import close as close
from admmdenoising.studies.spatial_placement.stats import MAIN, TOTAL

from .design import (
    CFG,
    DEV,
    GRID,
    LOCK,
    OUT,
    REFS,
    SEEDS,
    TEST,
    checked_run,
    guarded,
    verify_files,
)
from .select import independent


def settings_at(d):
    """Translate a decision into solver settings at its own and other chosen centers."""
    s, f, p = [d["decisions"][k]["rho"] for k in "SFP"]
    return {
        "P(S)": "P@" + s,
        "P(P)": "P@" + p,
        "F(S)": "F@" + s,
        "F(F)": "F@" + f,
        "S(S)": "S@" + s,
        "O": "O",
    }


def check_assignments(split, folder, parents, values, images):
    """Rebuild fold assignments and verify the settings applied to each scene."""
    assignments = defaultdict(dict)
    if split == DEV:
        selection = read_json(folder / "selection.json")
        check(
            independent(read_rows(folder / "per-case.csv.gz"), selection)
            == read_json(folder / "analysis.json")["independent_selection"],
            "Unverified selection",
        )
        for name, group in selection["grids"].items():
            for p in parents:
                for scope, record in (("full", group["full"]), ("folds", group["folds"][p])):
                    v = settings_at(record)
                    for label in CFG["comparisons"]["both_grids_full_and_folds"]:
                        x, y = label.split("-")
                        key = (
                            label
                            if (name, scope) == ("dense", "full")
                            else name + "/" + scope + "/" + label
                        )
                        assignments[key][p] = v[x], v[y]
        for r in GRID:
            for label in CFG["comparisons"]["fixed"]:
                pair = tuple("O" if k == "O" else k + "@" + r for k in label.split("-"))
                assignments["fixed/" + r + "/" + label] = dict.fromkeys(parents, pair)
        for k in "SFP":
            choices = tuple(
                k + "@" + selection["grids"][g]["full"]["decisions"][k]["rho"]
                for g in ("dense", "original")
            )
            assignments["tuning/" + k + "-" + k + "_old"] = dict.fromkeys(parents, choices)
        folds = list(read_rows(folder / "folds.csv"))
        check(
            len(folds) == 60
            and {(r["grid"], r["excluded"], r["solver"]) for r in folds}
            == set(product(("dense", "original"), parents, "SFP")),
            "Fold labels",
        )
        for r in folds:
            p = r["excluded"]
            record = selection["grids"][r["grid"]]["folds"][p]
            check(
                set(r["fitting_parents"].split("|")) == set(parents) - {p}
                and r["rho"] == record["decisions"][r["solver"]]["rho"]
                and int(r["fit_observations"]) == 162,
                "Held-out choice",
            )
        seen = set()
        for r in read_rows(folder / "out-of-fold.csv.gz"):
            p = r["case"].split("/")[0]
            record = selection["grids"][r["grid"]]["folds"][p]
            arm = settings_at(record)[r["role"]]
            key = r["grid"], r["case"], r["training_seed"], r["role"], r["reference"]
            sample = r["case"], int(r["training_seed"])
            check(
                key not in seen
                and p == r["excluded"]
                and arm == r["arm"]
                and images[arm, sample] == r["prediction_sha256"]
                and list(values[r["reference"], arm, sample][:2])
                == [float(r["q"]), float(r["rgb_rmse"])],
                "OOF identity",
            )
            seen.add(key)
        check(len(seen) == 6480, "Incomplete OOF")
    else:
        spec = read_json(LOCK)["spec"]["test"]
        roles = spec["roles"]
        for label in CFG["comparisons"][TEST]:
            assignments[label] = dict.fromkeys(parents, tuple(roles[t] for t in label.split("-")))
    stored = defaultdict(dict)
    for r in read_rows(folder / "assignments.csv.gz"):
        index = stored[r["name"]]
        check(r["parent"] not in index, "Duplicate assignment")
        index[r["parent"]] = r["candidate_setting"], r["baseline_setting"]
    check(stored == assignments, "Assignment mismatch")
    unique = {}
    labels = list(read_rows(folder / "contrast-index.csv"))
    check(
        len(labels) == len(assignments) and set(assignments) == {r["name"] for r in labels},
        "Label set",
    )
    used = set()
    for r in labels:
        a = assignments[r["name"]]
        k = r["contrast"]
        if k == "identity":
            check(all(x == y for x, y in a.values()), "False identity")
        else:
            check(assignments[k] == a and any(x != y for x, y in a.values()), "Invalid alias")
            unique[k] = a
            used.add(tuple(a[p] for p in parents))
    check(len(used) == len(unique), "Duplicate settings")
    return unique


def main_rows(folder, name):
    """Select combined-budget, fit-averaged rows for independent comparison."""
    result = {}
    for row in read_rows(folder / name):
        if row["spp"] == "both" and row["training_seed"] == "mean":
            index = row["contrast"], row["reference"]
            check(index not in result, index)
            result[index] = row
    return result


def replay(split):
    """Reconstruct matched scores and intervals from the fit-level export."""
    checked_run()
    if split == TEST:
        from .lock import gate

        gate()
    check(split in (DEV, TEST), split)
    folder = OUT / split
    approval = read_json(folder / "analysis.json")
    verify_files(approval["files"])
    verify_files(approval["source"])
    verify(folder / "coverage.json", approval["coverage"])
    verify_files(read_json(folder / "coverage.json")["files"])
    metrics = ["q", "rgb_rmse"] + MAIN
    values, lookup, images = {}, {}, {}
    for row in read_rows(folder / "per-case.csv.gz"):
        sample = row["case"], int(row["training_seed"])
        key = row["reference"], row["arm"], sample
        check(
            key not in values and sample[1] in SEEDS and row["split"] == split,
            "Repeated or foreign prediction",
        )
        v = np.array([float(row[m]) for m in metrics])
        check(abs(v[1] / float(row["raw_rgb_rmse"]) - v[0]) <= 1e-9, "Per-case denominator")
        values[key] = v
        images[row["arm"], sample] = row["prediction_sha256"]
        lookup[sample] = row["parent"], int(row["spp"])
    parents = sorted({p for p, _ in lookup.values()})
    n = len(parents)
    check(n == CFG["expected"][split]["parents"] and len(lookup) == n * 18, "Support")
    samples = sorted(lookup)
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        groups[lookup[s]].append(i)
    check(len(groups) == n * 2 and all(len(v) == 9 for v in groups.values()), "SPP support")
    assignments = check_assignments(split, folder, parents, values, images)
    draws = np.random.default_rng(74013).choice(n, (10000, n), replace=True)
    eff = main_rows(folder, "effects.csv")
    region = main_rows(folder, "regional.csv")
    effects = {}
    support = defaultdict(set)
    errors = Counter()
    for r in read_rows(folder / "paired.csv.gz"):
        s = r["case"], int(r["training_seed"])
        key = r["contrast"], r["reference"]
        a, b = assignments[key[0]][lookup[s][0]]
        check(
            s not in support[key] and (a, b) == (r["candidate"], r["baseline"]), "Mismatched pair"
        )
        support[key].add(s)
        x, y = values[key[1], a, s], values[key[1], b, s]
        for tag, actual in (("candidate", x), ("baseline", y), ("delta", x - y)):
            worst = float(
                np.abs(actual - np.array([float(r[m + "_" + tag]) for m in metrics])).max()
            )
            check(worst <= 1e-9, (key, "paired"))
            errors["paired"] = max(errors["paired"], worst)
    partial = Counter()
    for label, ref in product(assignments, REFS):
        key = label, ref
        er, rr = eff[key], region[key]
        check(support[key] == set(samples) and int(er["pairs"]) == n * 18, key)

        def resolve(side):
            """Gather one side of the contrast under its per-scene assignment."""
            units = np.array(
                [values[ref, assignments[label][lookup[s][0]][side], s] for s in samples]
            )
            # Average fits and repeats within each scene and budget first, preserving the two
            # budgets as equally weighted observations.
            cells = np.array([units[groups[p, spp]].mean(0) for p in parents for spp in (8, 32)])
            pv = 0.5 * (cells[::2] + cells[1::2])
            pv[:, [j for j, m in enumerate(metrics) if m in TOTAL]] *= 6
            return pv

        xc, yc = resolve(0), resolve(1)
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
            check(np.count_nonzero(db == 0) == int(er[name + "_undefined_ratios"]), "Ratio support")
            for suffix, array in (
                ("_delta", dc - db),
                ("_gain", 100 * (1 - dc[db != 0] / db[db != 0])),
            ):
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
            for suffix, val in (("candidate", xc[:, j]), ("baseline", yc[:, j]), ("delta", delta)):
                close(errors, "regional", val.mean() * scale, rr[m + "_" + suffix])
            low, high = np.percentile(delta[draws].mean(1) * scale, (2.5, 97.5))
            close(errors, "regional_lo", low, rr[m + "_delta_lo"])
            close(errors, "regional_hi", high, rr[m + "_delta_hi"])
        effects[key] = (xc - yc)[:, :2]
    check(set(eff) == set(effects) == set(region) == set(support), "Contrast key coverage")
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
        paired=sum(map(len, support.values())),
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


if __name__ == "__main__":
    guarded(lambda: replay(sys.argv[1]))
