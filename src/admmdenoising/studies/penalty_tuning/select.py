"""Full and cross-fitted center decisions. No test or file reader in this module."""

from collections import defaultdict
from itertools import product
from statistics import fmean

import numpy as np

from admmdenoising.studies.intermediate_training.data import canonical, check

from .design import ARMS, CFG, DEV, GRID, OLD, SEEDS, SETTINGS

GRIDS = {"dense": GRID, "original": OLD}


def choose(values, grid):
    """Select a penalty center from the complete development objective.

    Among settings within tolerance of the minimum, choose the smallest numeric center. The
    runner-up is the best remaining objective, so its error can be slightly lower than the
    selected value when the tie rule applies.
    """
    check(
        set(values) == set(grid)
        and len(grid) == len(values) >= 2
        and all(np.isfinite(x) for x in values.values()),
        "Incomplete or invalid optimization grid",
    )
    best = min(values.values())
    # Sort numeric values explicitly because the configuration stores penalty centers as strings.
    ties = sorted((r for r in grid if values[r] - best <= CFG["tie"]), key=float)
    winner = ties[0]
    runner = min((r for r in grid if r != winner), key=lambda r: (values[r], float(r)))
    return dict(
        rho=winner,
        q=values[winner],
        minimum=best,
        objectives=values,
        ties=ties,
        runner_up=runner,
        runner_up_q=values[runner],
        gap=values[runner] - values[winner],
        lower=winner == min(grid, key=float),
        upper=winner == max(grid, key=float),
    )


def verify_exclusion(parents, included, excluded):
    """Ensure each held-out scene is absent from the corresponding selection set."""
    check(
        len(set(parents)) == len(parents) == 10
        and excluded in parents
        and len(included) == 9
        and set(included) == set(parents) - {excluded},
        "Whole-parent exclusion failed",
    )


def primary_rows(rows):
    """Fail on foreign rows even if their reference or arm would otherwise be ignored."""
    primary = []
    for r in rows:
        check(
            r["split"] == DEV
            and r["arm"] in SETTINGS
            and r["reference"] in CFG["references"]
            and r["status"] == "ok"
            and r["distribution"] == "mixed"
            and r["conditioning"] == "spatial",
            "Selection requires only dev-v2 mixed spatial observations",
        )
        if r["reference"] == "mean":
            check(
                r["case"] == f"{r['parent']}/{int(r['spp']):02d}spp-r{int(r['repeat'])}"
                and int(r["training_seed"]) in SEEDS
                and r["rho"] == r["arm"][2:]
                and int(r["step"]) == (1 if r["arm"] == "O" else 8)
                and r["q"] != ""
                and np.isfinite(float(r["q"])),
                "Invalid selection row",
            )
            primary.append(r)
    return primary


def selections(rows):
    """Fit the registered grids on full and reduced development sets."""
    rows = primary_rows(rows)
    parents = sorted({r["parent"] for r in rows})
    check(len(parents) == 10, "Incomplete parents")
    values = {}
    for r in rows:
        key = r["arm"], r["parent"], int(r["spp"]), int(r["repeat"]), int(r["training_seed"])
        check(key not in values, "Duplicate development row")
        values[key] = float(r["q"])
    keys = list(product(SETTINGS, parents, (8, 32), (1, 2, 3), SEEDS))
    check(len(keys) == len(values) == 7200 and values.keys() == set(keys), "Missing grid cell")
    # Keep settings, parents, sample counts, repeats and training fits on separate axes so an
    # exclusion removes the entire requested unit.
    q = np.array([values[k] for k in keys]).reshape(40, 10, 2, 3, 3)
    result = dict(
        split=DEV,
        parents=parents,
        seeds=SEEDS,
        reference="mean",
        tolerance=CFG["tie"],
        rule=CFG["selection"],
        grids={},
    )
    for name, grid in GRIDS.items():

        def select(exclude=None, omit=None):
            """Recompute the objective using only the included scenes and training fits."""
            keep = [i for i, p in enumerate(parents) if p != exclude]
            fits = [i for i, s in enumerate(SEEDS) if s != omit]
            included = [parents[i] for i in keep]
            if exclude is not None:
                verify_exclusion(parents, included, exclude)
            check(len(fits) == 3 - int(omit is not None), "Seed exclusion")
            # Average fits, then three renders, both spp and parents, in order.
            avg = q[:, keep][..., fits].mean(4).mean(3).mean(2).mean(1)
            decisions = {
                a: choose({r: float(avg[SETTINGS.index(a + "@" + r)]) for r in grid}, grid)
                for a in ARMS
            }
            return dict(
                included=included,
                seeds=[SEEDS[i] for i in fits],
                cases=len(keep) * 6,
                observations_per_setting=len(keep) * 6 * len(fits),
                decisions=decisions,
                matched={a: decisions["S"]["rho"] for a in ("P", "F")},
            )

        result["grids"][name] = dict(
            centers=grid,
            full=select(),
            folds={p: select(exclude=p) for p in parents},
            omissions={str(s): select(omit=s) for s in SEEDS},
        )
    return result


def decisions(selection):
    """Enumerate the full-data, scene-fold and fit-omission decisions."""
    for name, group in selection["grids"].items():
        yield name, "full", "", group["full"]
        for p, v in group["folds"].items():
            yield name, "fold", p, v
        for s, v in group["omissions"].items():
            yield name, "omit_fit", s, v


def independent(rows, selection):
    """Second pass. Explicitly delete CSV cases before grouping and choosing any center."""
    all_rows = list(rows)
    check(all(r["split"] == "dev-v2" for r in all_rows), "Test row in development replay")
    cases = [r for r in all_rows if r["reference"] == "mean" and r["arm"] != "O"]
    parents = sorted({r["parent"] for r in cases})
    check(
        parents == selection["parents"] and len(parents) == 10 and len(cases) == 7020,
        "Replay population",
    )
    check(set(selection["grids"]) == set(GRIDS), "Replay grid")
    maximum, count, decided = 0.0, 0, {}
    for name, centers in GRIDS.items():
        group = selection["grids"][name]
        check(
            set(group["folds"]) == set(parents)
            and set(group["omissions"]) == set(map(str, SEEDS))
            and group["centers"] == centers,
            "Replay experiments",
        )
        for held, omit in (
            [(None, None)] + [(p, None) for p in parents] + [(None, s) for s in SEEDS]
        ):
            actual = (
                group["folds"][held]
                if held
                else group["omissions"][str(omit)]
                if omit
                else group["full"]
            )
            keep = [p for p in parents if p != held]
            fits = [s for s in (62026, 62027, 62028) if s != omit]
            chosen = {}
            support = [
                r
                for r in cases
                if r["parent"] != held and int(r["training_seed"]) != omit and r["rho"] in centers
            ]
            grouped = defaultdict(dict)
            for row in support:
                key = row["parent"], int(row["spp"]), int(row["repeat"]), int(row["training_seed"])
                bucket = grouped[row["arm"]]
                check(
                    key not in bucket and row["case"].split("/")[0] != held,
                    "Duplicate or leaked case",
                )
                bucket[key] = float(row["q"])
            cells = set(product(keep, (8, 32), (1, 2, 3), fits))
            check(
                actual["included"] == keep
                and actual["seeds"] == fits
                and actual["cases"] == 6 * len(keep)
                and actual["observations_per_setting"] == len(cells),
                "Selection support",
            )
            for solver in ("S", "F", "P"):
                objectives = {}
                for center in centers:
                    bucket = grouped[solver + "@" + center]
                    check(set(bucket) == cells, "Incomplete selection support")
                    objectives[center] = fmean(
                        fmean(
                            fmean(fmean(bucket[p, n, i, s] for s in fits) for i in (1, 2, 3))
                            for n in (8, 32)
                        )
                        for p in keep
                    )
                minimum = min(objectives.values())
                tied = sorted([c for c, v in objectives.items() if v <= minimum + 1e-7], key=float)
                winner = chosen[solver] = tied[0]
                runner = sorted(
                    (c for c in centers if c != winner), key=lambda c: (objectives[c], float(c))
                )[0]
                old = actual["decisions"][solver]
                check(
                    old["rho"] == winner
                    and old["ties"] == tied
                    and old["runner_up"] == runner
                    and old["lower"] == (winner == centers[0])
                    and old["upper"] == (winner == centers[-1])
                    and set(old["objectives"]) == set(centers),
                    "Choice or boundary mismatch",
                )
                maximum = max(
                    maximum,
                    abs(old["q"] - objectives[winner]),
                    abs(old["minimum"] - minimum),
                    abs(old["runner_up_q"] - objectives[runner]),
                    abs(old["gap"] - (objectives[runner] - objectives[winner])),
                    max(abs(old["objectives"][c] - v) for c, v in objectives.items()),
                )
                count += 1
            check(actual["matched"] == {"P": chosen["S"], "F": chosen["S"]}, "Matched transfer")
            if not held and not omit:
                decided[name] = chosen
    check(count == 84 and maximum <= 1e-12, "Independent selection replay")
    return dict(decisions=count, full=decided, max_error=maximum, selection=canonical(selection))


def role_map(decision):
    """Express each solver role at the designated solver's selected penalty."""
    s, f, p = (decision["decisions"][k]["rho"] for k in ("S", "F", "P"))
    return {
        "O": "O",
        "S(S)": "S@" + s,
        "P(S)": "P@" + s,
        "F(S)": "F@" + s,
        "P(P)": "P@" + p,
        "F(F)": "F@" + f,
    }
