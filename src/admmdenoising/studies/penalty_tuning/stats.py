"""Equal-weight scene effects. Cross-fitted choices are fixed within bootstrap draws."""

import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    check,
    immutable,
    read_json,
    read_rows,
    sha256,
)
from admmdenoising.studies.spatial_placement.stats import (
    IDX,
    MAIN,
    METRICS,
    PRIMARY,
    TOTAL,
    aggregate,
    differences,
    direction,
    primary,
    ratio,
    sensitivity,
    summary_values,
    with_interval,
)

from .contrasts import (
    TEST_LABELS,
    Contrasts,
    choice_rows,
    cross_scores,
    describe,
    fold_effects,
    frequencies,
    omission_rows,
)
from .design import (
    CFG,
    DEV,
    OLD,
    OUT,
    REFS,
    SEEDS,
    SETTINGS,
    TEST,
    checked_run,
    guarded,
    hashes,
    verify_files,
)
from .select import independent, selections
from .verify import save


def bootstrap(n):
    """Build normalized scene multiplicities shared by all paired bootstrap estimates."""
    idx = np.random.Generator(np.random.PCG64(CFG["bootstrap_seed"])).integers(
        0, n, (CFG["draws"], n)
    )
    return np.stack([(idx == i).sum(1) / n for i in range(n)], axis=1)


class Grid:
    """Align scores across settings, references, scenes, budgets, repeats and fits."""

    def __init__(self, split, settings, rows):
        """Validate case coverage and build the score arrays for each setting."""
        self.split = split
        self.n = CFG["expected"][split]["parents"]
        self.data = {(k, r): {} for k in settings for r in REFS}
        self.families, self.images = {}, {}
        for row in rows:
            name = row["arm"], row["reference"]
            cell = row["parent"], int(row["spp"]), int(row["repeat"]), int(row["training_seed"])
            check(
                row["split"] == split
                and name in self.data
                and cell not in self.data[name]
                and row["status"] == "ok"
                and row["zero_denominator"] == "False"
                and row["case"] == f"{cell[0]}/{cell[1]:02d}spp-r{cell[2]}",
                name,
            )
            self.data[name][cell] = [float(row[k]) for k in METRICS]
            check(
                self.families.setdefault(cell[0], row["family"]) == row["family"], "Family mismatch"
            )
            key = row["case"], cell[-1], name[0]
            check(
                self.images.setdefault(key, row["prediction_sha256"]) == row["prediction_sha256"],
                key,
            )
        self.parents = sorted(self.families)
        self.cells = list(product(self.parents, (8, 32), (1, 2, 3), SEEDS))
        check(
            len(self.parents) == self.n and len(self.images) == len(settings) * self.n * 18,
            "Population",
        )
        for name, v in list(self.data.items()):
            check(set(v) == set(self.cells), name)
            arr = np.array([v[c] for c in self.cells]).reshape(self.n, 2, 3, 3, -1)
            check(np.isfinite(arr).all(), "Nonfinite score")
            self.data[name] = arr
        self.draws = bootstrap(self.n)

    def scopes(self, arr):
        """Yield matched slices for combined and individual budgets and training seeds."""
        for si, spp in enumerate(("both", 8, 32)):
            for ti, seed in enumerate(("mean", *SEEDS)):
                data = arr[
                    :,
                    slice(None) if not si else slice(si - 1, si),
                    :,
                    slice(None) if not ti else slice(ti - 1, ti),
                ]
                yield spp, seed, data

    def summary(self):
        """Summarize error metrics for each setting and scoring reference."""
        for (k, r), arr in self.data.items():
            for spp, seed, subset in self.scopes(arr):
                _, p = aggregate(subset)
                yield dict(
                    split=self.split,
                    arm=k,
                    rho=k[2:],
                    reference=r,
                    spp=spp,
                    training_seed=seed,
                    parents=self.n,
                    images=self.n * subset.shape[1] * 3,
                    **summary_values(p),
                )

    def resolve(self, arms, r):
        """Gather one assigned setting per scene in the original parent order."""
        return np.stack([self.data[arm, r][pi] for pi, arm in enumerate(arms)])

    def paired(self, contrasts):
        """Export observation-level differences for each distinct comparison."""
        for name, (a, b) in contrasts.unique.items():
            for r in REFS:
                x, y = [self.resolve(k, r).reshape(-1, len(METRICS)) for k in (a, b)]
                for i, (p, spp, rep, seed) in enumerate(self.cells):
                    case = f"{p}/{spp:02d}spp-r{rep}"
                    pair = dict(
                        split=self.split,
                        contrast=name,
                        candidate=a[i // 18],
                        baseline=b[i // 18],
                        reference=r,
                        case=case,
                        parent=p,
                        family=self.families[p],
                        spp=spp,
                        repeat=rep,
                        training_seed=seed,
                    )
                    for m in PRIMARY + MAIN:
                        j = IDX[m]
                        pair[m + "_candidate"] = x[i, j]
                        pair[m + "_baseline"] = y[i, j]
                        pair[m + "_delta"] = x[i, j] - y[i, j]
                    yield pair

    def compute(self, contrasts):
        """Compute scene effects, uncertainty and regional and family breakdowns."""
        effects, regions, parents, families = [], [], [], []
        aliases = defaultdict(list)
        for item in contrasts.index.values():
            aliases[item["contrast"]].append(item["name"])
        for order, (name, (a, b)) in enumerate(contrasts.unique.items(), 1):
            for r in REFS:
                # Resolve fold choices before resampling. A repeated scene carries its original
                # selected settings into every bootstrap draw.
                candidate, baseline = self.resolve(a, r), self.resolve(b, r)
                for (spp, seed, x), (_, _, y) in zip(
                    self.scopes(candidate), self.scopes(baseline), strict=True
                ):
                    oc, pc = aggregate(x)
                    ob, pb = aggregate(y)
                    tag = dict(
                        split=self.split,
                        order=order,
                        contrast=name,
                        labels="|".join(aliases[name]),
                        candidate=describe(a),
                        baseline=describe(b),
                        reference=r,
                        spp=spp,
                        training_seed=seed,
                        parents=self.n,
                        pairs=int(np.prod(x.shape[:4])),
                    )
                    effect = tag.copy()
                    for m, col in zip(PRIMARY, ("q", "e"), strict=True):
                        j = IDX[m]
                        differences(
                            effect,
                            col,
                            pc[:, j],
                            pb[:, j],
                            oc[..., j] - ob[..., j],
                            self.parents,
                            self.draws,
                        )
                    effect["opposite_q_e"] = np.sign(effect["q_delta"]) != np.sign(
                        effect["e_delta"]
                    )
                    effects.append(effect)
                    if seed == "mean":
                        regional = tag.copy()
                        for metric in MAIN:
                            j = IDX[metric]
                            factor = self.n if metric in TOTAL else 1
                            vec = (pc[:, j] - pb[:, j]) * factor
                            regional[metric + "_candidate"] = pc[:, j].mean() * factor
                            regional[metric + "_baseline"] = pb[:, j].mean() * factor
                            with_interval(regional, metric + "_delta", vec.mean(), self.draws @ vec)
                        regions.append(regional)
                    if spp != "both" and seed != "mean":
                        continue
                    for i, p in enumerate(self.parents):
                        row = dict(
                            **tag,
                            parent=p,
                            family=self.families[p],
                            candidate_setting=a[i],
                            baseline_setting=b[i],
                        )
                        for metric in PRIMARY + MAIN:
                            j = IDX[metric]
                            col = "e" if metric == "rgb_rmse" else metric
                            row[col + "_candidate"] = pc[i, j]
                            row[col + "_baseline"] = pb[i, j]
                            row[col + "_delta"] = pc[i, j] - pb[i, j]
                        row["direction"] = direction(row["q_delta"])
                        parents.append(row)
                    for family in sorted(set(self.families.values())):
                        mask = [self.families[p] == family for p in self.parents]
                        row = dict(**tag, family=family, n_parents=sum(mask))
                        for metric in PRIMARY + MAIN:
                            j = IDX[metric]
                            col = "e" if metric == "rgb_rmse" else metric
                            reduce = np.sum if metric in TOTAL else np.mean
                            c, d = reduce(pc[mask, j]), reduce(pb[mask, j])
                            row[col + "_candidate"], row[col + "_baseline"], row[col + "_delta"] = (
                                c,
                                d,
                                c - d,
                            )
                            if metric in PRIMARY:
                                row[col + "_gain"] = ratio(c, d)
                        families.append(row)
        return effects, regions, parents, families


def labeled(contrasts, effects):
    """Restore scientific labels, including roles that resolve to identical settings."""
    main = {(r["contrast"], r["reference"]): r for r in effects if primary(r)}
    for item in contrasts.index.values():
        for ref in REFS:
            label = item["contrast"]
            fields = {
                k: v
                for k, v in main[next(iter(contrasts.unique)), ref].items()
                if k.startswith(("q_", "e_"))
            }
            if label == "identity":
                fields = {k: 0 if k.endswith(("_delta", "_gain")) else None for k in fields}
            else:
                fields = {k: main[label, ref][k] for k in fields}
            row = dict(**item, reference=ref, **fields)
            for m in ("q", "e"):
                flip = None
                if item["context"].endswith("/folds"):
                    full = (
                        item["label"]
                        if item["context"].startswith("dense")
                        else "original/full/" + item["label"]
                    )
                    original = contrasts.index[full]["contrast"]
                    if original != "identity":
                        flip = np.sign(main[original, ref][m + "_delta"]) != np.sign(
                            row[m + "_delta"]
                        )
                row[m + "_sign_change_vs_full"] = flip
            yield row


def analyze(split):
    """Run split-specific selection or transfer analysis from the verified ledger."""
    run = checked_run()
    out = OUT / split
    transfer = selection = None
    if split == TEST:
        from .lock import LOCK, gate

        gate()
        transfer = read_json(LOCK)["spec"]["test"]
        methods = transfer["settings"]
    else:
        check(split == DEV, split)
        methods = SETTINGS
    coverage = read_json(out / "coverage.json")
    verify_files(coverage["files"])
    grid = Grid(split, methods, read_rows(out / "per-case.csv.gz"))
    evidence = {}
    if split == DEV:
        selection = selections(read_rows(out / "per-case.csv.gz"))
        evidence = independent(read_rows(out / "per-case.csv.gz"), selection)
        immutable(out / "selection.json", selection)
    contrasts = Contrasts(split, grid.parents, selection, transfer)
    summary = list(grid.summary())
    effects, reg, parents, families = grid.compute(contrasts)
    tables = {
        "summary.csv": summary,
        "effects.csv": effects,
        "regional.csv": reg,
        "by-parent.csv.gz": parents,
        "by-family.csv.gz": families,
        "paired.csv.gz": grid.paired(contrasts),
        "assignments.csv.gz": contrasts.assignments(),
        "contrast-index.csv": list(contrasts.index.values()),
        "comparisons.csv": labeled(contrasts, effects),
        "reference-sensitivity.csv": sensitivity(effects, parents),
    }
    if split == DEV:
        choices = list(choice_rows(selection))
        tables.update(
            {
                "grid.csv": [
                    dict(**r, archive=r["rho"] in OLD or r["arm"] == "O")
                    for r in summary
                    if primary(r) and r["reference"] == "mean"
                ],
                "boundary.csv": choices,
                "folds.csv": [r for r in choices if r["scope"] == "fold"],
                "seed-omissions.csv": omission_rows(grid, selection),
                "choice-frequencies.csv": frequencies(selection),
                "out-of-fold.csv.gz": cross_scores(grid, selection),
                "fold-effects.csv": fold_effects(grid, contrasts),
            }
        )
    for name, rows in tables.items():
        save(out / name, rows)
    sizes = Counter((r["contrast"], r["reference"]) for r in read_rows(out / "paired.csv.gz"))
    check(
        set(sizes) == set(product(contrasts.unique, REFS)) and set(sizes.values()) == {grid.n * 18},
        "Pair counts",
    )
    files = hashes([out / k for k in tables] + ([out / "selection.json"] if split == DEV else []))
    immutable(
        out / "analysis.json",
        dict(
            coverage=sha256(out / "coverage.json"),
            files=files,
            parents=grid.parents,
            source=hashes(
                [
                    source_file(n + ".py")
                    for n in ("e13_stats", "e13_contrasts", "e13_select", "e12_stats")
                ]
            ),
            independent_selection=evidence,
            labels=len(contrasts.index),
            contrasts=len(contrasts.unique),
            pairs_per_contrast_reference=grid.n * 18,
            total_pairs=sum(sizes.values()),
            seed=74013,
            draws=10000,
        ),
    )
    print(
        split,
        len(tables),
        "tables",
        len(contrasts.unique),
        "unique comparisons",
        sum(sizes.values()),
        "pairs",
        evidence,
        flush=True,
    )


def align():
    """Match development and test effects under the same named roles."""
    from .lock import gate

    gate()
    tables = {}
    for split in (DEV, TEST):
        verify_files(read_json(OUT / split / "analysis.json")["files"])
        index = {
            r["name"]: r["contrast"]
            for r in read_rows(OUT / split / "contrast-index.csv")
            if r["transfer"] == "True"
        }
        check(set(index) == set(TEST_LABELS), "Transfer roster")
        data = {
            (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
            for r in read_rows(OUT / split / "effects.csv")
            if r["contrast"] in index.values()
        }
        tables[split] = index, data
    for i in TEST_LABELS:
        for j in TEST_LABELS:
            check(
                (tables[DEV][0][i] == tables[DEV][0][j])
                == (tables[TEST][0][i] == tables[TEST][0][j]),
                "Different alias classes",
            )
    rows = []
    for order, name in enumerate(TEST_LABELS, 1):
        alias = tables[TEST][0][name]
        if name != alias:
            continue
        for ref, spp, seed in product(REFS, ("both", "8", "32"), ("mean", *map(str, SEEDS))):
            dev_key = tables[DEV][0][name], ref, spp, seed
            row = dict(
                order=order,
                contrast=name,
                labels="|".join(k for k, v in tables[TEST][0].items() if v == name),
                reference=ref,
                spp=spp,
                training_seed=seed,
            )
            for split, prefix in ((DEV, "dev_"), (TEST, "test_")):
                record = tables[split][1][tables[split][0][name], ref, spp, seed]
                check(
                    record["candidate"] == tables[DEV][1][dev_key]["candidate"]
                    and record["baseline"] == tables[DEV][1][dev_key]["baseline"],
                    "Different transfer settings",
                )
                row.update(
                    {
                        prefix + k: v
                        for k, v in record.items()
                        if k.startswith(("q_", "e_"))
                        or k in ("parents", "pairs", "candidate", "baseline")
                    }
                )
            for m in ("q", "e"):
                d, t = [float(row[p + m + "_delta"]) for p in ("dev_", "test_")]
                row[m + "_sign_change"] = np.sign(d) != np.sign(t)
                row[m + "_direction_change"] = direction(d) != direction(t)
            rows.append(row)
    check(len(rows) == len(tables[DEV][1]) == len(tables[TEST][1]), "Aligned transfer support")
    save(OUT / "transfer.csv", rows)


def main():
    """Dispatch split analysis or the final comparison across splits."""
    (action,) = sys.argv[1:]
    if action == "transfer":
        align()
    else:
        analyze(action)


if __name__ == "__main__":
    guarded(main)
