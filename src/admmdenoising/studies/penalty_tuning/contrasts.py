"""Resolve labels to per-parent settings, then deduplicate exact assignments."""

from collections import Counter
from itertools import product

import numpy as np

from admmdenoising.studies.intermediate_training.data import check

from .design import ARMS, CFG, DEV, GRID, REFS, SEEDS, TEST
from .select import decisions, role_map

FULL = "dense/full"
TEST_LABELS = CFG["comparisons"][TEST]
DEV_LABELS = CFG["comparisons"]["both_grids_full_and_folds"]


class Contrasts:
    def __init__(self, split, parents, selection=None, transfer=None):
        """Initialize Contrasts with split, parents, selection, transfer."""
        self.parents = parents
        self.split = split
        self.unique = {}
        self.index = {}
        self.signatures = {}
        self.assignment = {}
        n = len(parents)

        def add(context, label, left, right):
            """Append an entry for E13 contrasts."""
            if isinstance(left, str):
                left = (left,) * n
            if isinstance(right, str):
                right = (right,) * n
            check(len(left) == len(right) == n, "Unbalanced contrast")
            name = label if context == FULL else context + "/" + label
            signature = left, right
            if left == right:
                key = "identity"
            else:
                key = self.signatures.setdefault(signature, name)
                self.unique[key] = signature
            check(name not in self.index, "Duplicate label")
            self.index[name] = dict(
                split=split,
                context=context,
                label=label,
                name=name,
                contrast=key,
                transfer=context == FULL and label in TEST_LABELS,
                alias=key != name,
                identical=left == right,
                candidate=describe(left),
                baseline=describe(right),
            )
            self.assignment[name] = signature

        if split == TEST:
            for r in transfer["comparisons"]:
                add(FULL, r["label"], r["candidate"], r["baseline"])
                check(
                    self.index[r["label"]]["contrast"] == (r["unique"] or "identity"),
                    "Transfer alias",
                )
            return
        check(split == DEV and selection["parents"] == parents, "Selection parent alignment")
        for grid in ("dense", "original"):
            group = selection["grids"][grid]
            for kind in ("full", "folds"):
                maps = [
                    role_map(group["full"] if kind == "full" else group["folds"][p])
                    for p in parents
                ]
                for label in DEV_LABELS:
                    a, b = label.split("-")
                    add(
                        grid + "/" + kind,
                        label,
                        tuple(m[a] for m in maps),
                        tuple(m[b] for m in maps),
                    )
        dense, original = (role_map(selection["grids"][g]["full"]) for g in ("dense", "original"))
        for a in ARMS:
            label = a + "(" + a + ")"
            add("tuning", a + "-" + a + "_old", dense[label], original[label])
        for center in GRID:
            for label in CFG["comparisons"]["fixed"]:
                x, y = [a + "@" + center if a != "O" else "O" for a in label.split("-")]
                add("fixed/" + center, label, x, y)

    def assignments(self):
        """Yield assignments for E13 contrasts."""
        for name, (a, b) in self.assignment.items():
            for p, c, d in zip(self.parents, a, b, strict=True):
                yield dict(**self.index[name], parent=p, candidate_setting=c, baseline_setting=d)


def describe(sequence):
    """Return describe for E13 contrasts."""
    return sequence[0] if len(set(sequence)) == 1 else "by parent"


def choice_rows(selection):
    """Yield choice rows for E13 contrasts using decisions."""
    for name, kind, excluded, rec in decisions(selection):
        for k, d in rec["decisions"].items():
            yield dict(
                grid=name,
                scope=kind,
                excluded=excluded,
                solver=k,
                fitting_parents="|".join(rec["included"]),
                seeds="|".join(map(str, rec["seeds"])),
                cases=rec["cases"],
                fit_observations=rec["observations_per_setting"],
                rho=d["rho"],
                q=d["q"],
                minimum=d["minimum"],
                runner_up=d["runner_up"],
                runner_up_q=d["runner_up_q"],
                gap=d["gap"],
                ties="|".join(d["ties"]),
                lower=d["lower"],
                upper=d["upper"],
                matched_F=rec["matched"]["F"],
                matched_P=rec["matched"]["P"],
            )


def frequencies(selection):
    """Yield frequencies for E13 contrasts using Counter."""
    for name, group in selection["grids"].items():
        for solver in ARMS:
            tally = Counter(v["decisions"][solver]["rho"] for v in group["folds"].values())
            check(sum(tally.values()) == 10, "Choice count")
            for r in group["centers"]:
                yield dict(
                    grid=name,
                    solver=solver,
                    rho=r,
                    fold_count=tally[r],
                    full=group["full"]["decisions"][solver]["rho"] == r,
                )


def cross_scores(grid, selection):
    """Yield cross scores for E13 contrasts using role_map, product."""
    seen = set()
    for name, group in selection["grids"].items():
        for pi, p in enumerate(grid.parents):
            fit = group["folds"][p]
            check(p not in fit["included"] and len(fit["included"]) == 9, "Excluded-parent leak")
            roles = role_map(fit)
            for role, k in roles.items():
                for ref, si, ri, ti in product(REFS, range(2), range(3), range(3)):
                    spp, rep, seed = (8, 32)[si], ri + 1, SEEDS[ti]
                    case = f"{p}/{spp:02d}spp-r{rep}"
                    key = name, case, role, ref, seed
                    check(key not in seen, "Duplicate out-of-fold score")
                    seen.add(key)
                    x = grid.data[k, ref][pi, si, ri, ti]
                    yield dict(
                        grid=name,
                        split=DEV,
                        excluded=p,
                        case=case,
                        family=grid.families[p],
                        spp=spp,
                        repeat=rep,
                        training_seed=seed,
                        role=role,
                        arm=k,
                        rho=k[2:],
                        reference=ref,
                        q=x[0],
                        rgb_rmse=x[1],
                        raw_rgb_rmse=x[2],
                        prediction_sha256=grid.images[case, seed, k],
                    )
    check(len(seen) == 2 * 60 * 3 * 6 * 3, "Out-of-fold cardinality")


def fold_effects(grid, contrasts):
    """Yield fold effects for E13 contrasts using product, result."""
    for name, ref, label in product(("dense", "original"), REFS, DEV_LABELS):
        key = name + "/folds/" + label
        full = label if name == "dense" else name + "/full/" + label
        a, b = contrasts.assignment[key]
        c, d = contrasts.assignment[full]
        for i, parent in enumerate(grid.parents):

            def result(k):
                """Return result for E13 contrasts."""
                return grid.data[k, ref][i].mean(2).mean(1).mean(0)

            pa, pb, pc, pd = [result(v[i]) for v in (a, b, c, d)]
            row = dict(
                grid=name,
                label=label,
                parent=parent,
                reference=ref,
                fit_pairs=18,
                observations=6,
                candidate=a[i],
                baseline=b[i],
                full_candidate=c[i],
                full_baseline=d[i],
            )
            for j, col in enumerate(("q", "e")):
                row[col + "_candidate"] = pa[j]
                row[col + "_baseline"] = pb[j]
                row[col + "_delta"] = pa[j] - pb[j]
                row[col + "_full_delta"] = pc[j] - pd[j]
                row[col + "_parent_sign_change"] = np.sign(pa[j] - pb[j]) != np.sign(pc[j] - pd[j])
            yield row


def omission_rows(grid, selection):
    """Yield omission rows for E13 contrasts using choice_rows, role_map."""
    for choice in choice_rows(selection):
        if choice["scope"] != "omit_fit":
            continue
        group = selection["grids"][choice["grid"]]
        seed = int(choice["excluded"])
        roles = role_map(group["omissions"][str(seed)])
        solver = choice["solver"]
        keep = [s != seed for s in SEEDS]
        row = dict(**choice, full_rho=group["full"]["decisions"][solver]["rho"])
        for role, label in (
            ("S(S)", "scalar"),
            ("P(S)", "matched_P"),
            ("F(S)", "matched_F"),
            ("P(P)", "tuned_P"),
            ("F(F)", "tuned_F"),
        ):
            scores = (
                grid.data[roles[role], "mean"][:, :, :, keep, :].mean(3).mean(2).mean(1).mean(0)
            )
            row[label + "_q"], row[label + "_e"] = scores[:2]
        yield row
