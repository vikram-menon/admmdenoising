"""E14 reductions. Each split is reduced on its own, with the same masks in paired arms."""

import csv
import gzip
import itertools
from collections import Counter, defaultdict
from io import StringIO
from math import fsum
from time import perf_counter

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as d

from .metrics import ARMS, PAIRS, SIGNS, STATES, ratio, region_rates, shares
from .run import progress, read_block, write_bytes
from .source import SPLITS, C, compare, indexed

REFS = C["references"]
SPP = ("both", 8, 32)
MEANS = (
    "q",
    "rgb_rmse",
    "raw_rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "dim_mae",
    "highlight_rmse",
    "highlight_mae",
    "highlight_bias",
    "luminance_rmse",
    "luminance_bias",
    "psnr_db",
    "ssim",
    "display_mse",
)
EVENTS = (
    "raw",
    "output",
    "persistent",
    "new",
    "excess",
    "new_excess",
    "corrected",
    "overcorrected",
    "eligible_new",
)
TRANS = tuple(x + "_to_" + y for x in STATES for y in STATES)
SUMS = (
    "pixels",
    "raw_ok",
    "capped",
    "eligible_highlights",
    "lost_highlights",
    "dim_n",
    "highlight_n",
    "dim_negative",
    "dim_positive",
    "highlight_negative",
    "highlight_positive",
    "excess_total",
    *TRANS,
    *(k + "_" + s for _, s in SIGNS for k in EVENTS),
)
MAIN = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_mae",
    "highlight_bias",
    "luminance_bias",
    "luminance_rmse",
    "psnr_db",
    "ssim",
    "lost_highlights",
    "excess_total",
    *(
        k + "_" + s
        for _, s in SIGNS
        for k in ("output", "persistent", "new", "excess", "new_excess")
    ),
)
PAIR_EVENTS = (
    "enter",
    "exit",
    "stay",
    "switch_in",
    "switch_out",
    "from_ok",
    "to_ok",
    "reintroduced_corrected",
    "reintroduced_reversed",
    "removed_corrected",
    "removed_reversed",
    "enter_eligible",
    "exit_eligible",
    "enter_excess",
    "exit_excess",
    "stay_excess_delta",
)
EPS = C["bootstrap"]["epsilon"]
FIELDS = (
    "split",
    "case",
    "family",
    "parent",
    "integrator",
    "spp",
    "repeat",
    "first_seed",
    "last_seed",
)


def export(folder, name, records, verify=False):
    """Deterministic gzip, full Python float precision and empty fields for NA."""
    it = iter(records)
    first = next(it)
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, first.keys(), lineterminator="\n")
    writer.writeheader()
    for i, row in enumerate(itertools.chain([first], it), 1):
        assert row.keys() == first.keys(), (name, row.keys() ^ first.keys())
        writer.writerow(row)
    data = buf.getvalue().encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, compresslevel=5, mtime=0)
    if verify:
        assert (folder / name).read_bytes() == data, name
    else:
        write_bytes(folder / name, data)
    return i


def projections(row, keys):
    """Keep only the requested grouping fields."""
    return {k: row[k] for k in keys}


def total(vs):
    """Sum integer counts exactly and use accurate summation for floating quantities."""
    return sum(vs) if isinstance(vs[0], int) else fsum(vs)


def summarize(rows):
    """Average frame errors and pool event counts with their proper denominators."""
    n = len(rows)
    assert n > 0
    out = {k: fsum(v[k] for v in rows) / n for k in MEANS if k != "q"}
    # Keep the number of defined normalized errors alongside their mean. Absolute errors and counts
    # still include cases with zero raw error.
    q = [r["q"] for r in rows if r["q"] is not None]
    out.update(q=ratio(fsum(q), len(q)), q_support=len(q))
    for k in SUMS:
        out[k] = total([v[k] for v in rows])
    pixels = out["pixels"]
    out["capped_fraction"] = out["capped"] / pixels
    out["lost_rate"] = ratio(out["lost_highlights"], out["eligible_highlights"])
    out["lost_per_mp"] = out["lost_highlights"] * 1e6 / pixels
    for _, s in SIGNS:
        old = out["raw_" + s]
        nout = out["output_" + s]
        assert nout == out["persistent_" + s] + out["new_" + s]
        for name in EVENTS:
            k = name + "_" + s
            out[k + "_per_mp"] = out[k] * 1e6 / pixels
        for name, n in (
            ("persistent", old),
            ("corrected", old),
            ("overcorrected", old),
            ("new", pixels - old),
            ("output", pixels),
            ("raw", pixels),
        ):
            k = name + "_" + s
            out[k + "_rate"] = ratio(out[k], n)
        out["excess_" + s + "_per_outlier"] = ratio(out["excess_" + s], nout)
    return out


def assemble(job, src):
    """Join verified case blocks into frame, transition, region and consistency tables."""
    cases, raw, paired, pairs, bins, reconciliation = [], [], [], [], [], []
    for e in src.cases:
        base = projections(e, FIELDS)
        block = read_block(job, e, src)
        idx = indexed(block["scores"], ("reference", "arm"))
        for v in block["scores"]:
            ref, a = v["reference"], v["arm"]
            source = src.row(e, a, ref)
            meta = projections(
                source,
                (
                    "method",
                    "group",
                    "checkpoint",
                    "model",
                    "backend",
                    "conditioning",
                    "sigma_255",
                    "c_sha256",
                    "w_sha256",
                    "solver",
                    "step",
                    "rho",
                    "alpha",
                    "training_seed",
                    "prediction",
                    "array",
                    "archive_sha256",
                    "prediction_sha256",
                    "input_digest",
                    "target_sha256",
                    "status",
                ),
            )
            cases.append(
                dict(
                    run=job["run"],
                    **e,
                    **meta,
                    source_run=source["run"],
                    map_variant=source["solver"],
                    map_replicate=None,
                    reused=True,
                    new_calls=0,
                    archived_seconds=source["total_s"],
                    receipt_sha256=src.receipts[e["split"]][e["case"]],
                    **v,
                )
            )
            raw.append(
                dict(
                    **base,
                    reference=ref,
                    arm=a,
                    **projections(v, SUMS),
                    **{
                        k: x
                        for k, x in v.items()
                        if k.endswith(("_rate", "_per_mp", "_per_outlier"))
                    },
                )
            )
            if ref == "mean":
                old = src.earlier.get((e["split"], e["case"], source["method"], ref), {})
                prev = src.old_files.get((e["case"],), {})
                reconciliation.append(
                    dict(
                        **base,
                        arm=a,
                        method=source["method"],
                        source=source["prediction"],
                        receipt_sha256=src.receipts[e["split"]][e["case"]],
                        archive_sha256=source["archive_sha256"],
                        input_sha256=e["input_sha256"],
                        input_digest=source["input_digest"],
                        prediction_sha256=source["prediction_sha256"],
                        w_sha256=source["w_sha256"],
                        verified_references=3,
                        E10_exact_counts=True,
                        E08_file=old.get("prediction"),
                        E08_array=old.get("array"),
                        E08_archive_sha256=prev.get("archive"),
                        E08_input_digest=old.get("input_digest"),
                        E08_prediction_sha256=old.get("prediction_sha256"),
                        E08_same_image=True if old else None,
                    )
                )
        for v in block["pairs"]:
            ref, pair = v["reference"], v["contrast"]
            a, b = idx[ref, pair[0]], idx[ref, pair[-1]]
            assert (a["q"] is None) == (b["q"] is None)
            for _, s in SIGNS:
                assert a["output_" + s] - b["output_" + s] == v["net_" + s]
            pairs.append(dict(**base, **v))
            row = dict(
                **base,
                reference=ref,
                contrast=pair,
                candidate=pair[0],
                baseline=pair[-1],
                candidate_sha256=src.row(e, pair[0])["prediction_sha256"],
                baseline_sha256=src.row(e, pair[-1])["prediction_sha256"],
            )
            for k in MAIN:
                row["candidate_" + k], row["baseline_" + k] = a[k], b[k]
                row["delta_" + k] = a[k] - b[k] if a[k] is not None else None
            paired.append(row)
        bins.extend(dict(**base, **v) for v in block["regions"])
    return cases, raw, paired, pairs, bins, reconciliation


def regions(bins):
    """Combine additive region statistics before calculating group rates."""
    groups = defaultdict(list)
    for row in bins:
        group = "volumes" if row["integrator"] == "volpath" else "surfaces"
        labels = (row["parent"], group) if group == "volumes" else (group,)
        for name in labels:
            for spp in ("both", str(row["spp"])):
                key = (row["split"], row["reference"], name, spp, row["partition"], row["region"])
                groups[key].append(row)
    for (split, ref, group, spp, part, name), rows in groups.items():
        data = dict(partition=part, region=name)
        for k in rows[0]:
            if k not in FIELDS and k not in ("reference", "gradient_p90", "partition", "region"):
                data[k] = total([v[k] for v in rows])
        yield dict(
            split=split,
            reference=ref,
            group=group,
            spp=spp,
            parents=len({v["parent"] for v in rows}),
            observations=len(rows),
            **region_rates(data),
        )


def region_cases(bins):
    """Organize regional measurements by case for within-frame comparisons."""
    for row in bins:
        r = {k: v for k, v in row.items() if k not in (*FIELDS, "reference", "gradient_p90")}
        yield dict(
            **projections(row, FIELDS),
            reference=row["reference"],
            gradient_p90=row["gradient_p90"],
            **region_rates(r),
        )


def resampling():
    """Count scene multiplicities for the shared bootstrap draws."""
    boot = C["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(boot["seed"]))
    ids = rng.integers(20, size=(boot["draws"], 20))
    return np.array([np.bincount(row, minlength=20) for row in ids], float)


def effects(meta, ps, by, pair, weights):
    """Compute paired percentile intervals via bootstrap multiplicities."""
    assert len(ps) == 20 and ps == sorted(ps)
    for k in MAIN:
        a, b = (np.array([by[p, arm][k] for p in ps], float) for arm in (pair[0], pair[-1]))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        dif = a - b
        scale = 1 if k in SUMS else 1 / len(ps)
        x, y = (float(z.sum() * scale) for z in (a, b))
        xs, ys = (weights @ z * scale for z in (a, b))
        lower, upper = np.percentile(xs - ys, C["bootstrap"]["percentiles"])
        direction = 0 if k.endswith("_bias") else (-1 if k in ("psnr_db", "ssim") else 1)
        gain = lo = hi = undefined = None
        if direction == 1:
            gain = 100 * (1 - x / y) if y else None
            undefined = int((ys == 0).sum())
            if not undefined:
                lo, hi = np.percentile(100 * (1 - xs / ys), C["bootstrap"]["percentiles"])
        worst = int(np.argmax(direction * dif if direction else abs(dif)))
        yield dict(
            **meta,
            contrast=pair,
            metric=k,
            parents=20,
            candidate=x,
            baseline=y,
            delta=x - y,
            lower=float(lower),
            upper=float(upper),
            gain_pct=gain,
            gain_lower=lo,
            gain_upper=hi,
            undefined_ratio_draws=undefined,
            wins=int((direction * dif < -EPS).sum()) if direction else None,
            ties=int((abs(dif) <= EPS).sum()) if direction else None,
            losses=int((direction * dif > EPS).sum()) if direction else None,
            worst_parent=ps[worst],
            worst_parent_delta=dif[worst],
        )


def contribution(meta, pair, sign, selected, deltas, agg, pair_rows):
    """Attribute a paired change in flagged pixels to the selected scenes."""
    x, y = agg[pair[0]], agg[pair[-1]]
    values = shares(deltas, selected)
    n = x["pixels"]
    assert values["net"] == x["output_" + sign] - y["output_" + sign]
    row = dict(
        **meta,
        contrast=pair,
        sign=sign,
        **values,
        pixels=n,
        net_per_mp=values["net"] * 1e6 / n,
        raw=y["raw_" + sign],
        raw_per_mp=y["raw_" + sign + "_per_mp"],
        eligible_new=y["eligible_new_" + sign],
        eligible_highlights=y["eligible_highlights"],
    )
    for name, v in (("candidate", x), ("baseline", y)):
        for key in (
            "q",
            "rgb_rmse",
            "dim_rmse",
            "dim_bias",
            "highlight_mae",
            "highlight_rmse",
            "lost_highlights",
            "lost_rate",
            "luminance_bias",
            "excess_total",
        ):
            row[name + "_" + key] = v[key]
        for k in ("output", "new", "persistent", "excess", "new_excess"):
            for suffix in ("", "_per_mp", "_rate" if "excess" not in k else ""):
                row[name + "_" + k + suffix] = v[k + "_" + sign + suffix]
        row[name + "_severity"] = v["excess_" + sign + "_per_outlier"]
    for k in (
        "q",
        "rgb_rmse",
        "dim_rmse",
        "dim_bias",
        "highlight_mae",
        "highlight_rmse",
        "lost_highlights",
        "excess",
        "new_excess",
        "new",
        "persistent",
        "excess_total",
    ):
        row["delta_" + k] = row["candidate_" + k] - row["baseline_" + k]
    for k in PAIR_EVENTS:
        row[k] = total([v[k + "_" + sign] for v in pair_rows])
    assert row["net"] == row["enter"] - row["exit"] == row["delta_persistent"] + row["delta_new"]
    for k in ("enter", "exit"):
        row[k + "_per_mp"] = row[k] * 1e6 / n
        row[k + "_rate"] = ratio(row[k], row[k + "_eligible"])
    row["delta_from_raw_ok"] = sum(v["delta_ok_" + sign] for v in pair_rows)
    row["delta_from_raw_opposite"] = row["delta_new"] - row["delta_from_raw_ok"]
    return row


def summarize_groups(cases, pairs):
    """Reduce each split by scene and family and compute exclusions and repeat ranges."""
    summaries, parents, families, contributions, excluded, ranges, estimates = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    weights = resampling()
    for split, ref, spp in itertools.product(SPLITS, REFS, SPP):
        meta = dict(split=split, reference=ref, spp=spp)
        subset = [
            r
            for r in cases
            if r["split"] == split and r["reference"] == ref and (spp == "both" or r["spp"] == spp)
        ]
        idx = indexed(subset, ("case", "arm"))
        pair_idx = defaultdict(list)
        for v in pairs:
            if v["split"] == split and v["reference"] == ref and (spp == "both" or spp == v["spp"]):
                x, y = (idx[v["case"], a] for a in (v["contrast"][0], v["contrast"][-1]))
                changes = {k: x[k] - y[k] for k in MAIN}
                for _, s in SIGNS:
                    changes["delta_ok_" + s] = x["ok_to_" + s] - y["ok_to_" + s]
                pair_idx[v["parent"], v["contrast"]].append(dict(**v, **changes))
        ps = sorted({r["parent"] for r in subset})
        assert len(ps) == 20 and len(subset) == (360 if spp == "both" else 180)
        vs = C["volumes"][split]
        rest = [p for p in ps if p not in vs]
        fam = {r["parent"]: r["family"] for r in subset}
        integ = {r["parent"]: r["integrator"] for r in subset}
        groups = [("all", ps), ("volumes", vs), ("surfaces", rest)]
        groups += [("parent", [p]) for p in ps]
        groups += [("family", [p for p in ps if fam[p] == f]) for f in sorted(set(fam.values()))]
        groups += [("omit", [p for p in ps if p != v]) for v in vs]
        by = {
            (p, a): summarize([r for r in subset if r["parent"] == p and r["arm"] == a])
            for p in ps
            for a in ARMS
        }
        for pair in PAIRS:
            estimates.extend(effects(meta, ps, by, pair, weights))
            if spp != "both":
                for p in vs:
                    block = pair_idx[p, pair]
                    assert len(block) == 3
                    for key in (
                        *MAIN,
                        *("net_" + s for _, s in SIGNS),
                        *("enter_" + s for _, s in SIGNS),
                        *("exit_" + s for _, s in SIGNS),
                    ):
                        values = [r[key] for r in block]
                        ranges.append(
                            dict(
                                **meta,
                                parent=p,
                                contrast=pair,
                                metric=key,
                                estimate=total(values)
                                if key in SUMS or key not in MAIN
                                else fsum(values) / 3,
                                repeat_min=min(values),
                                repeat_max=max(values),
                                **{
                                    "r" + str(r["repeat"]): value for r, value in zip(block, values)
                                },
                            )
                        )
        for scope, chosen in groups:
            label = {"family": fam[chosen[0]], "parent": chosen[0]}.get(scope, scope)
            omit = [v for v in vs if v not in chosen]
            if scope == "omit":
                label = "without-" + omit[0]
            count = len(chosen) * (6 if spp == "both" else 3)
            common = dict(**meta, scope=scope, group=label, parents=len(chosen), observations=count)
            agg = {}
            for a in ARMS:
                rows = [r for r in subset if r["arm"] == a and r["parent"] in chosen]
                assert len(rows) == count
                v = agg[a] = summarize(rows)
                assert v["q_support"] == count
                row = dict(**common, arm=a, **v)
                if scope == "parent":
                    parents.append(
                        dict(**row, parent=label, family=fam[label], integrator=integ[label])
                    )
                elif scope == "family":
                    families.append(row)
                elif scope != "omit":
                    summaries.append(row)
            if scope == "family":
                continue
            for pair in PAIRS:
                subset_pairs = [r for p in chosen for r in pair_idx[p, pair]]
                assert len(subset_pairs) == count
                for _, sign in SIGNS:
                    deltas = {
                        p: by[p, pair[0]]["output_" + sign] - by[p, pair[-1]]["output_" + sign]
                        for p in ps
                    }
                    row = contribution(common, pair, sign, chosen, deltas, agg, subset_pairs)
                    if scope != "omit":
                        contributions.append(row)
                    if scope in ("all", "omit", "surfaces"):
                        excluded.append(dict(**row, excluded=",".join(omit) or "none"))
    excluded.sort(
        key=lambda r: (
            SPLITS.index(r["split"]),
            REFS.index(r["reference"]),
            SPP.index(r["spp"]),
            PAIRS.index(r["contrast"]),
            r["sign"],
            {"all": 0, "omit": 1, "surfaces": 2}[r["scope"]],
        )
    )
    return summaries, parents, families, contributions, excluded, ranges, estimates


def sensitivity(summaries, parents):
    """Compare paired directions under the mean and each individual reference."""
    lookup = indexed(summaries + parents, ("split", "group", "spp", "arm", "reference"))

    def direction(x):
        """Treat changes within numerical tolerance as ties."""
        return (x > EPS) - (x < -EPS)

    for r in summaries:
        if r["arm"] != "O" or r["reference"] != "mean":
            continue
        split, group, spp = r["split"], r["group"], r["spp"]
        ps = sorted(
            {
                v["parent"]
                for v in parents
                if v["split"] == split
                and (group == "all" or (v["integrator"] == "volpath") == (group == "volumes"))
            }
        )
        for pair in PAIRS:
            for k in MAIN:

                def delta(label, ref):
                    """Look up a group's paired difference for one reference."""
                    a, b = [lookup[split, label, spp, arm, ref][k] for arm in (pair[0], pair[-1])]
                    return a - b

                values = {ref: delta(group, ref) for ref in REFS}
                changes = [p for p in ps if direction(delta(p, "A")) != direction(delta(p, "B"))]
                yield dict(
                    split=split,
                    group=group,
                    spp=spp,
                    contrast=pair,
                    metric=k,
                    **values,
                    direction_change_AB=direction(values["A"]) != direction(values["B"]),
                    direction_change_from_mean=any(
                        direction(values[ref]) != direction(values["mean"]) for ref in ("A", "B")
                    ),
                    parents=len(ps),
                    changed_parents=len(changes),
                    parent_ids="|".join(changes),
                )


def historical(summaries, contributions):
    """Cross-check aggregate counts against the earlier studies."""
    checks = []
    for split in SPLITS:
        table = indexed(d.rows(d.REP / split / "regional.csv"), ("group", "reference"))
        for r in summaries:
            if r["split"] != split or r["group"] != "all" or r["spp"] != "both":
                continue
            src = table[C["arms"][r["arm"]][0], r["reference"]]
            for k in list(src)[8:]:
                compare(r[k], src[k], k)
                checks.append(
                    dict(
                        split=split,
                        reference=r["reference"],
                        arm=r["arm"],
                        metric=k,
                        archived=src[k],
                        rebuilt=r[k],
                        difference=float(r[k]) - float(src[k]),
                    )
                )
            if split == d.TEST and r["reference"] == "mean":
                assert (r["output_pos"], r["output_neg"]) == {
                    "O": (32906, 20175),
                    "S": (39296, 25915),
                    "F": (37512, 22627),
                }[r["arm"]]
    for r in contributions:
        if (r["split"], r["reference"], r["contrast"], r["spp"]) == (d.TEST, "mean", "F-O", "both"):
            if r["group"] in ("volumes", "all", "surfaces"):
                assert (
                    r["net"]
                    == {"all": (4606, 2452), "volumes": (4203, 2558), "surfaces": (403, -106)}[
                        r["group"]
                    ][r["sign"] == "neg"]
                )
    return checks


def tables(folder, job, src, verify=False):
    """Write or independently compare the complete set of numeric tables."""
    cases, raw, paired, pairs, bins, checks = assemble(job, src)
    summaries, parents, families, contributions, excluded, ranges, estimates = summarize_groups(
        cases, pairs
    )
    history = historical(summaries, contributions)
    sizes = {}
    for name, rows in (
        ("per-case.csv.gz", cases),
        ("raw-transitions.csv.gz", raw),
        ("paired.csv.gz", paired),
        ("pair-transitions.csv.gz", pairs),
        ("reconciliation.csv", checks),
        ("regions.csv.gz", region_cases(bins)),
        ("region-summary.csv.gz", regions(bins)),
        ("summary.csv", summaries),
        ("by-parent.csv.gz", parents),
        ("family.csv.gz", families),
        ("contributions.csv", contributions),
        ("leave-volumes-out.csv", excluded),
        ("repeat-ranges.csv", ranges),
        ("effects.csv", estimates),
        ("regional.csv", history),
        ("reference-sensitivity.csv", sensitivity(summaries, parents)),
    ):
        sizes[name] = export(folder, name, rows, verify)
    return sizes, cases, contributions


def analyze(folder, job, src):
    """Build tables and figures and record their sizes and runtime."""
    from .figures import figures

    start = perf_counter()
    sizes, cases, contributions = tables(folder, job, src)
    print("Tables", sizes, flush=True)
    sizes["crops.csv"] = figures(folder, src, cases, contributions)
    outputs = d.hashes(
        [folder / name for name in [*sizes, "figures.json"]] + list(folder.glob("*.png"))
    )
    scripts = d.hashes([source_file("e14_tables.py"), source_file("e14_figures.py")])
    d.write(
        folder / "analysis.json",
        dict(
            command=__import__("sys").orig_argv,
            row_counts=sizes,
            files=outputs,
            sources=scripts,
            elapsed_s=perf_counter() - start,
            utc=d.now(),
        ),
        replace=True,
    )
    progress(job, "tables and figures", 240)
