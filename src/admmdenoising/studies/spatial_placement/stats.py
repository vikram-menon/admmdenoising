"""E12 balanced paired contrasts. All inputs are saved per-prediction scores on one split."""

import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from admmdenoising.studies.intermediate_training.data import (
    check,
    immutable,
    now,
    read_json,
    read_rows,
    sha256,
)

from .design import (
    CFG,
    DEV,
    GROUPS,
    IMAGE,
    NATIVE,
    OUT,
    PLACED,
    REFS,
    REPS,
    ROLES,
    SEEDS,
    TEST,
    XFER,
    checked_run,
    comparisons,
    gate,
    guarded,
    hashes,
    verify_files,
)
from .verify import save

PRIMARY = ["q", "rgb_rmse"]
AVERAGE = PRIMARY + [
    "raw_rgb_rmse",
    "luminance_bias",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_mae",
    "psnr_db",
    "ssim",
    "luminance_rmse",
    "highlight_bias",
]
TOTAL = ["pixels", "eligible_highlights", "lost_highlights", "dim_n", "highlight_n"] + [
    f"{v}_{s}"
    for s in ("pos", "neg")
    for v in ("raw", "eligible_new", "persistent", "new", "output", "excess", "new_excess")
]
METRICS = AVERAGE + TOTAL
MAIN = [
    "luminance_bias",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_mae",
    "lost_highlights",
] + [
    f"{v}_{s}"
    for s in ("pos", "neg")
    for v in ("persistent", "new", "output", "excess", "new_excess")
]
PER_MP = [k for k in TOTAL if k.startswith(("persistent_", "new_", "output_", "excess_", "lost_"))]
IDX = {k: i for i, k in enumerate(METRICS)}
EPS = CFG["tie"]


def direction(x):
    """Classify lower candidate error as a win, allowing a numerical tie."""
    return "win" if x < -EPS else "loss" if x > EPS else "tie"


def counts(d):
    """Count wins, ties and losses over the supplied paired differences."""
    return (int((d < -EPS).sum()), int((np.abs(d) <= EPS).sum()), int((d > EPS).sum()))


def reduce_scores(data, axis):
    """Average the requested axis after combining replicated map controls.

    The full array is indexed by parent scene, sample count, render repeat, training fit and
    metric. Keeping those axes distinct lets callers average repeated fits without inflating
    the number of observed pixels.
    """
    return data.mean(axis=axis)


def aggregate(data):
    """Average fits before reducing observations to scene errors and event totals."""
    check(
        data.ndim == 5 and data.shape[2] == 3 and data.shape[-1] == len(METRICS), "Unbalanced grid"
    )
    x = reduce_scores(data, 3)
    images = x.shape[1] * x.shape[2]
    by_parent = x.mean(axis=2).mean(axis=1)
    # Restore totals across images after averaging fits. Multiple trained predictions for one frame
    # do not create extra observed pixels.
    by_parent[:, len(AVERAGE) :] *= images
    return x, by_parent


def interval(samples):
    """Return the central 95 percent of the sampled estimates."""
    a, b = np.percentile(samples, [2.5, 97.5])
    return float(a), float(b)


def with_interval(row, key, val, draws):
    """Attach an estimate and its percentile bounds under the same field prefix."""
    row[key] = float(val)
    row[key + "_lo"], row[key + "_hi"] = interval(draws)


def ratio(a, b):
    """Compute relative improvement only when the baseline is nonzero."""
    return None if b == 0 else 100 * (1 - a / b)


def differences(row, metric, a, b, obs, ids, weights):
    """Report matched scene effects, gain intervals and the worst scene regression."""
    prefix = metric + "_"
    ca, ba = a.mean(), b.mean()
    aa, bb = weights @ a, weights @ b
    row[prefix + "candidate"], row[prefix + "baseline"] = ca, ba
    with_interval(row, prefix + "delta", ca - ba, aa - bb)
    # A bootstrap draw with zero baseline error still has a
    # valid difference but no percentage gain.
    valid = bb != 0
    row[prefix + "undefined_ratios"] = int((~valid).sum())
    row[prefix + "gain"] = ratio(ca, ba)
    row[prefix + "gain_lo"], row[prefix + "gain_hi"] = (
        interval(100 * (1 - aa[valid] / bb[valid])) if valid.any() else (None, None)
    )
    for label, v in (("", a - b), ("observation_", obs)):
        for k, c in zip(("wins", "ties", "losses"), counts(v), strict=True):
            row[prefix + label + k] = c
    row[prefix + "worst_parent"] = ids[int(np.argmax(a - b))]
    row[prefix + "worst_delta"] = float(np.max(a - b))


def summary_values(p):
    """Convert pooled event counts into rates using each event's eligible pixels."""
    a = {k: float((p[:, j].sum() if k in TOTAL else p[:, j].mean())) for j, k in enumerate(METRICS)}
    for m in PER_MP:
        a[m + "_per_mp"] = a[m] * 1e6 / a["pixels"]
    for k, den in [("lost_highlights", "eligible_highlights")] + [
        (name + "_" + s, d + "_" + s)
        for s in ("pos", "neg")
        for name, d in (("new", "eligible_new"), ("persistent", "raw"))
    ]:
        a[k + "_rate"] = a[k] / a[den] if a[den] else None
    return a


def boot(parents):
    """Represent resampled scenes as normalized counts for paired matrix products."""
    n = len(parents)
    indices = np.random.Generator(np.random.PCG64(74012)).integers(0, n, (10000, n))
    return np.stack([(indices == i).sum(1) / n for i in range(n)], axis=1)


def label(g, a, b):
    """Build a stable key from conditioning, candidate and baseline."""
    return "/".join((g, a, b))


def kind(g, a, b):
    """Distinguish placement comparisons from the other registered tests."""
    return "placement" if a in PLACED or b in PLACED or a in REPS or b in REPS else "information"


class Grid:
    """Align penalty variants and model fits on the same observation axes."""

    def __init__(self, split):
        """Check the exported score grid and combine replicated map controls."""
        self.split = split
        self.n = CFG["expected"][split]["parents"]
        self.data = {(g, k, r): {} for g in GROUPS for k in ROLES[split][g] for r in REFS}
        self.families = {}
        self.cases = {}
        for row in read_rows(OUT / split / "per-case.csv.gz"):
            name = row["conditioning"], row["arm"], row["reference"]
            cell = row["parent"], int(row["spp"]), int(row["repeat"]), int(row["training_seed"])
            values = [float(row[k]) for k in METRICS]
            check(
                cell not in self.data[name]
                and row["split"] == split
                and row["status"] == "ok"
                and row["zero_denominator"] == "False"
                and row["case"] == f"{cell[0]}/{cell[1]:02d}spp-r{cell[2]}",
                name,
            )
            self.data[name][cell] = values
            check(
                self.families.setdefault(cell[0], row["family"]) == row["family"], "Family mismatch"
            )
            self.cases[cell[:3]] = row["case"]
        self.parents = sorted(self.families)
        self.cells = list(product(self.parents, (8, 32), (1, 2, 3), SEEDS))
        check(len(self.parents) == self.n and len(self.cases) == 6 * self.n, "Parent/spp support")
        for name, v in list(self.data.items()):
            check(set(v) == set(self.cells), name)
            arr = np.array([v[c] for c in self.cells]).reshape(self.n, 2, 3, 3, -1)
            check(np.isfinite(arr).all(), "Nonfinite score")
            self.data[name] = arr
        if split == DEV:
            for k, arms in REPS.items():
                for r in REFS:
                    self.data["spatial", k, r] = np.mean(
                        [self.data["spatial", a, r] for a in arms], axis=0
                    )
        self.draws = boot(self.parents)

    def scopes(self, arr):
        """Select one budget and fit or their corresponding combined groups."""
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
        """Yield method metrics for each combination of scoring target, budget and fit."""
        for (g, k, r), arr in self.data.items():
            for spp, seed, subset in self.scopes(arr):
                _, p = aggregate(subset)
                yield dict(
                    split=self.split,
                    conditioning=g,
                    arm=k,
                    reference=r,
                    spp=spp,
                    training_seed=seed,
                    parents=self.n,
                    images=self.n * subset.shape[1] * 3,
                    realizations=len(REPS.get(k, [k])),
                    **summary_values(p),
                )

    def paired(self):
        """Emit matched observation differences for every approved contrast."""
        for g, a, b in comparisons(self.split):
            for r in REFS:
                x = self.data[g, a, r].reshape(-1, len(METRICS))
                y = self.data[g, b, r].reshape(-1, len(METRICS))
                for i, cell in enumerate(self.cells):
                    p, spp, rep, seed = cell
                    pair = dict(
                        split=self.split,
                        contrast=label(g, a, b),
                        conditioning=g,
                        candidate=a,
                        baseline=b,
                        reference=r,
                        case=self.cases[cell[:3]],
                        parent=p,
                        family=self.families[p],
                        spp=spp,
                        repeat=rep,
                        training_seed=seed,
                        candidate_maps=len(REPS.get(a, [a])),
                        baseline_maps=len(REPS.get(b, [b])),
                    )
                    for m in PRIMARY + MAIN:
                        j = IDX[m]
                        pair[m + "_candidate"] = x[i, j]
                        pair[m + "_baseline"] = y[i, j]
                        pair[m + "_delta"] = x[i, j] - y[i, j]
                    yield pair

    def compute(self):
        """Compute uncertainty and retain regional, parent and family breakdowns."""
        effects, regions, parents, families = [], [], [], []
        for order, (g, a, b) in enumerate(comparisons(self.split), 1):
            for r in REFS:
                candidate, baseline = self.data[g, a, r], self.data[g, b, r]
                for (spp, seed, x), (_, _, y) in zip(
                    self.scopes(candidate), self.scopes(baseline), strict=True
                ):
                    oc, pc = aggregate(x)
                    ob, pb = aggregate(y)
                    tag = dict(
                        split=self.split,
                        order=order,
                        contrast=label(g, a, b),
                        kind=kind(g, a, b),
                        transfer=[g, a, b] in XFER,
                        conditioning=g,
                        candidate=a,
                        baseline=b,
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
                    for idx, p in enumerate(self.parents):
                        row = dict(**tag, parent=p, family=self.families[p])
                        for metric in PRIMARY + MAIN:
                            j = IDX[metric]
                            col = "e" if metric == "rgb_rmse" else metric
                            row[col + "_candidate"] = pc[idx, j]
                            row[col + "_baseline"] = pb[idx, j]
                            row[col + "_delta"] = pc[idx, j] - pb[idx, j]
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


def primary(row):
    """Identify comparisons combining both budgets and averaging the paired fits."""
    return str(row["spp"]) == "both" and str(row["training_seed"]) == "mean"


def sensitivity(effects, parents):
    """Check whether changing references reverses overall or scene-level effects."""
    full = {(r["contrast"], r["reference"]): r for r in effects if primary(r)}
    unit = defaultdict(dict)
    for r in parents:
        if primary(r):
            unit[r["contrast"], r["reference"]][r["parent"]] = r
    for k, ref in full:
        if ref != "mean":
            continue
        row = dict(split=full[k, ref]["split"], contrast=k)
        for metric in ("q", "e"):
            for t in REFS:
                d = full[k, t][metric + "_delta"]
                row[t + "_" + metric + "_delta"] = d
                row[t + "_" + metric + "_gain"] = full[k, t][metric + "_gain"]
                row[t + "_" + metric + "_direction"] = direction(d)
                if t != "mean":
                    refdelta = full[k, "mean"][metric + "_delta"]
                    row[t + "_" + metric + "_sign_change"] = np.sign(d) != np.sign(refdelta)
                    row[t + "_" + metric + "_parents_changed"] = "|".join(
                        p
                        for p, v in unit[k, t].items()
                        if np.sign(v[metric + "_delta"])
                        != np.sign(unit[k, "mean"][p][metric + "_delta"])
                    )
        yield row


def replicates(effects):
    """Compare individual map realizations with their pooled control results."""
    for ref in REFS:
        by_pair = {
            (r["candidate"], r["baseline"]): r
            for r in effects
            if primary(r) and r["reference"] == ref and r["conditioning"] == "spatial"
        }
        for k, arms in {**REPS, "flip": ["flip"]}.items():
            for comparison in ("P-control", "control-S"):

                def lookup(arm):
                    """Find the aligned-versus-control or control-versus-scalar effect."""
                    return by_pair["P", arm] if comparison == "P-control" else by_pair[arm, "S"]

                names = [lookup(m) for m in arms]
                for idx, row in enumerate(names, 1):
                    yield dict(
                        group=k,
                        realization=idx,
                        n=len(names),
                        q_min=min(r["q_delta"] for r in names),
                        q_max=max(r["q_delta"] for r in names),
                        e_min=min(r["e_delta"] for r in names),
                        e_max=max(r["e_delta"] for r in names),
                        group_q_delta=lookup(k)["q_delta"],
                        group_e_delta=lookup(k)["e_delta"],
                        **row,
                    )


def ranking(summary):
    """Order methods within each reference using the combined summaries."""
    for ref in REFS:
        cells = {
            (r["conditioning"], r["arm"]): r
            for r in summary
            if primary(r) and r["reference"] == ref
        }
        for g in GROUPS:
            for k in NATIVE:
                row = dict(conditioning=g, reference=ref, rule=k)
                for m in PRIMARY + MAIN:
                    row[m + "_native"] = cells[g, k][m]
                    row[m + "_P_histogram"] = cells[g, "rank-" + k][m] if g == "spatial" else None
                yield row


def write_analysis(split):
    """Write the split's comparison tables and measurement index."""
    out = OUT / split
    coverage = read_json(out / "coverage.json")
    verify_files(coverage["files"])
    grid = Grid(split)
    summary = list(grid.summary())
    effects, reg, parents, families = grid.compute()
    tables = {
        "summary.csv": summary,
        "effects.csv": effects,
        "regional.csv": reg,
        "by-parent.csv.gz": parents,
        "by-family.csv.gz": families,
        "paired.csv.gz": grid.paired(),
        "reference-sensitivity.csv": sensitivity(effects, parents),
    }
    region = {(r["contrast"], r["reference"]): r for r in reg if primary(r)}
    for name in ("placement", "information"):
        table_name = "placement.csv" if name == "placement" else "image-controls.csv"
        tables[table_name] = [
            {**r, **region[r["contrast"], r["reference"]]}
            for r in effects
            if primary(r) and r["kind"] == name
        ]
    if split == DEV:
        tables.update(
            {"replicates.csv": replicates(effects), "native-vs-rank.csv": ranking(summary)}
        )
    for name, rows in tables.items():
        save(out / name, rows)
    sizes = Counter((r["contrast"], r["reference"]) for r in read_rows(out / "paired.csv.gz"))
    check(
        len(sizes) == 3 * len(comparisons(split)) and set(sizes.values()) == {grid.n * 18},
        "Pair counts",
    )
    immutable(
        out / "analysis.json",
        dict(
            coverage=sha256(out / "coverage.json"),
            source=sha256(Path(__file__)),
            files=hashes([out / k for k in tables]),
            parents=grid.parents,
            contrasts=len(comparisons(split)),
            pairs_per_contrast_reference=grid.n * 18,
            total_pairs=sum(sizes.values()),
            seed=74012,
            draws=10000,
        ),
    )
    print(split, "wrote", len(tables), "tables", sum(sizes.values()), "pairs", flush=True)


def transfer():
    """Align the six registered contrasts across development and test."""
    gate()
    tables = {}
    for s in (DEV, TEST):
        verify_files(read_json(OUT / s / "analysis.json")["files"])
        tables[s] = {
            (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
            for r in read_rows(OUT / s / "effects.csv")
            if r["transfer"] == "True"
        }
    rows = []
    for order, (g, a, b) in enumerate(XFER, 1):
        for ref, spp, seed in product(REFS, ("both", "8", "32"), ("mean", *map(str, SEEDS))):
            key = label(g, a, b), ref, spp, seed
            row = dict(order=order, contrast=key[0], reference=ref, spp=spp, training_seed=seed)
            for split, prefix in ((DEV, "dev_"), (TEST, "test_")):
                row.update(
                    {
                        prefix + k: v
                        for k, v in tables[split][key].items()
                        if k.startswith(("q_", "e_")) or k in ("parents", "pairs")
                    }
                )
            for m in ("q", "e"):
                d, t = [float(row[p + m + "_delta"]) for p in ("dev_", "test_")]
                row[m + "_sign_change"] = np.sign(d) != np.sign(t)
                row[m + "_direction_change"] = direction(d) != direction(t)
            rows.append(row)
    check(len(rows) == len(tables[DEV]) == len(tables[TEST]) == 216, "Transfer support")
    save(OUT / "transfer.csv", rows)


def main():
    """Dispatch split analysis or comparison of the completed split summaries."""
    (arg,) = sys.argv[1:]
    checked_run()
    if arg == "transfer":
        transfer()
    else:
        check(arg in ROLES, arg)
        if arg == TEST:
            gate()
        write_analysis(arg)


if __name__ == "__main__":
    guarded(main)
