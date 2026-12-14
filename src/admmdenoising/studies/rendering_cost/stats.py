"""E07 descriptive paired comparisons. Parents, never repetitions, are bootstrap units."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

from admmdenoising.studies.pooled_variance.metrics import save_csv

from .plan import OUT, C, read_json
from .score import INTERVALS, METRICS, REFS

SCORES = (*METRICS, "dim_bias", "highlight_bias", "raw_rgb_rmse")
MEASURES = (*METRICS, "total_s")
DIRECT = ("optix", "oidn", "frozen", "1k-spatial", "drunet", "bm3d")
POOLS = ("raw", *DIRECT, "any-single", "raw-or-single")


def mean(rows, k):
    """Average a field only if every required row has a value."""
    vals = [r[k] for r in rows]
    return float(np.mean(vals)) if vals and None not in vals else None


@lru_cache(None)
def draws(n):
    """Generate a reproducible matrix of resampled scene indices."""
    return np.random.default_rng(C["seed"]).integers(n, size=(C["draws"], n))


def ci(x):
    """Take the central 95 percent of the supplied resamples."""
    return np.percentile(x, [2.5, 97.5]).tolist()


def paired(a, b):
    """Estimate the paired scene difference and its uncertainty."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape and a.ndim == 1 and a.size > 0 and np.isfinite(a + b).all()
    delta = a - b
    sample = draws(len(a))
    aa = a[sample].mean(axis=1)
    bb = b[sample].mean(axis=1)
    lo, hi = ci(aa - bb)
    gl, gu = ci(100 * (1 - aa / bb)) if np.all(bb > 0) else (None, None)
    t = C["tie"]
    return dict(
        candidate_mean=float(a.mean()),
        baseline_mean=float(b.mean()),
        delta=float(delta.mean()),
        lo=lo,
        hi=hi,
        gain_pct=float(100 * (1 - a.mean() / b.mean())) if b.mean() > 0 else None,
        gain_lo=gl,
        gain_hi=gu,
        wins=int(sum(delta < -t)),
        ties=int(sum(abs(delta) <= t)),
        losses=int(sum(delta > t)),
        worst_delta=float(delta.max()),
    )


def reduce_seeds(rows):
    """Collapse independent render repeats within each scene and method."""
    grouped = defaultdict(list)
    for x in rows:
        grouped[x["reference"], x["parent"], x["key"]].append(x)
    data = {}
    for ident, cases in grouped.items():
        ref, parent, k = ident
        assert sorted(x["repeat"] for x in cases) == [1, 2, 3]
        m = cases[0]
        row = {
            f: m[f]
            for f in (
                "key",
                "method",
                "alias",
                "model",
                "spp",
                "solver",
                "mode",
                "step",
                "rho",
                "sigma_255",
                "conditioning",
                "alpha",
                "guide_acquisition",
            )
        }
        row.update(reference=ref, parent=parent, family=m["family"], seeds=len(cases))
        row.update({s: mean(cases, s) for s in SCORES})
        for field in INTERVALS:
            row[field] = float(np.median([x[field] for x in cases]))
        data[ident] = row
    return data


def aggregate(data):
    """Require every parent before forming an overall method result."""
    grouped = defaultdict(list)
    for (ref, p, k), row in data.items():
        grouped[ref, k].append(row)
    result = {}
    for (ref, k), rows in sorted(grouped.items()):
        rows.sort(key=lambda a: a["parent"])
        if len(rows) != len(C["parents"]):
            continue
        assert [x["parent"] for x in rows] == C["parents"]
        values = {s: mean(rows, s) for s in (*SCORES, *INTERVALS)}
        for s in MEASURES:
            a = np.array([x[s] for x in rows])
            values[s + "_lo"], values[s + "_hi"] = ci(a[draws(len(rows))].mean(1))
        values["median_parent_s"] = float(np.median([x["total_s"] for x in rows]))
        row = {f: v for f, v in rows[0].items() if f not in ("family", "parent", "seeds")}
        result[ref, "ALL", k] = dict(
            **(row | values), parent="ALL", parents=len(rows), observations=len(rows) * 3
        )
    return result


def point_groups(data):
    """Group comparable operating points by target reference and parent."""
    groups = defaultdict(list)
    for (ref, p, k), row in data.items():
        groups[ref, p].append(row)
    for (ref, p), rows in sorted(groups.items()):
        yield ref, p, sorted(rows, key=lambda x: x["key"])


def equivalent(candidate, options):
    """Find both the lowest-sample and fastest alternatives meeting the error target."""
    matches = [r for r in options if r["rgb_rmse"] <= candidate["rgb_rmse"]]
    low = min(matches, key=lambda r: (r["spp"], r["total_s"], r["key"]), default=None)
    fast = min(matches, key=lambda r: (r["total_s"], r["spp"], r["key"]), default=None)
    return dict(
        target_rgb_rmse=candidate["rgb_rmse"],
        target_s=candidate["total_s"],
        tested=len(options),
        reached=len(matches),
        unreachable=not matches,
        lowest_spp=low["spp"] if low else None,
        lowest_key=low["key"] if low else "",
        lowest_s=low["total_s"] if low else None,
        lowest_rgb_rmse=low["rgb_rmse"] if low else None,
        fastest_key=fast["key"] if fast else "",
        fastest_spp=fast["spp"] if fast else None,
        fastest_s=fast["total_s"] if fast else None,
        fastest_rgb_rmse=fast["rgb_rmse"] if fast else None,
        qualifier_speedup_x=candidate["total_s"] / fast["total_s"] if fast else None,
    )


def pool(rows, family):
    """Select eligible raw or single-pass alternatives for a cost comparison."""
    for r in rows:
        if r["solver"] == "raw" and family in ("raw", "raw-or-single"):
            yield r
        if r["solver"] == "single" and family in (r["model"], "any-single", "raw-or-single"):
            yield r


def equivalences(data):
    """Report measured alternatives that reach each method's reconstruction error."""
    for ref, p, rows in point_groups(data):
        for c in rows:
            for family in POOLS:
                options = list(pool(rows, family))
                if options:
                    yield dict(
                        reference=ref,
                        parent=p,
                        candidate=c["key"],
                        pool=family,
                        **equivalent(c, options),
                    )


def frontier(rows):
    """Keep methods for which no alternative dominates in both time and error."""
    return {
        a["key"]
        for a in rows
        # Require at least one strict improvement. Two methods with identical time and error both
        # remain on the frontier.
        if not any(
            b["total_s"] <= a["total_s"]
            and b["rgb_rmse"] <= a["rgb_rmse"]
            and (b["rgb_rmse"] < a["rgb_rmse"] or b["total_s"] < a["total_s"])
            for b in rows
        )
    }


def compute_budgets(data):
    """Compare measured methods within the defined time budgets and mark the frontier."""
    comparisons = []
    front = []
    for ref, p, rows in point_groups(data):
        names = {r["key"]: r for r in rows}
        efficient = frontier(rows)
        for r in rows:
            dominates = [
                v["key"]
                for v in rows
                if v["total_s"] < r["total_s"] and v["rgb_rmse"] < r["rgb_rmse"]
            ]
            front.append(
                dict(
                    reference=ref,
                    parent=p,
                    key=r["key"],
                    rgb_rmse=r["rgb_rmse"],
                    total_s=r["total_s"],
                    on_frontier=r["key"] in efficient,
                    strictly_dominated_by=" ".join(dominates),
                )
            )
        for key in C["budgets"]:
            if key not in names:
                continue
            anchor = names[key]
            fits = [r for r in rows if r["total_s"] <= anchor["total_s"]]
            best = min(fits, key=lambda r: (r["rgb_rmse"], r["total_s"], r["key"]))
            for r in rows:
                delta = r["rgb_rmse"] - anchor["rgb_rmse"]
                seconds = r["total_s"] - anchor["total_s"]
                comparisons.append(
                    dict(
                        reference=ref,
                        parent=p,
                        anchor=key,
                        candidate=r["key"],
                        budget_s=anchor["total_s"],
                        anchor_rgb_rmse=anchor["rgb_rmse"],
                        candidate_s=r["total_s"],
                        candidate_rgb_rmse=r["rgb_rmse"],
                        delta_s=seconds,
                        overrun_s=max(seconds, 0.0),
                        delta_rgb_rmse=delta,
                        fits=seconds <= 0,
                        meets_quality=delta <= 0,
                        meets_both=delta <= 0 and seconds <= 0,
                        candidate_speedup_at_anchor_quality_x=(
                            anchor["total_s"] / r["total_s"] if delta <= 0 else None
                        ),
                        lowest_error_fit=best["key"],
                    )
                )
    return comparisons, front


def budget_summary(data, comparisons):
    """Reduce per-scene budget outcomes and report their uncertainty."""
    out = []
    for r in comparisons:
        if r["parent"] != "ALL":
            continue
        ref, c, b = r["reference"], r["candidate"], r["anchor"]
        v = [data[ref, p, c] for p in C["parents"]]
        w = [data[ref, p, b] for p in C["parents"]]
        tmp = dict(
            **r,
            parents=len(v),
            overruns=sum(x["total_s"] > y["total_s"] for x, y in zip(v, w)),
            both_count=sum(
                x["total_s"] <= y["total_s"] and x["rgb_rmse"] <= y["rgb_rmse"]
                for x, y in zip(v, w)
            ),
        )
        for metric in ("rgb_rmse", "total_s", "dim_rmse", "highlight_rmse"):
            effect = paired([x[metric] for x in v], [y[metric] for y in w])
            tmp.update({metric + "_" + k: a for k, a in effect.items()})
        out.append(tmp)
    return out


def pairs(methods):
    """Enumerate matched solver and denoiser comparisons at each sample budget."""
    for k, m in methods.items():
        s = m["spp"]
        if m["step"] > 1:
            name = m["model"]
            if m["solver"] != "scalar":
                yield "penalty", k, f"matched/{name}/k8/scalar@{s}"
            yield "loop-vs-identical-first", k, f"{name}/first@{s}"
            yield "loop-vs-standalone", k, f"{name}/single@{s}"
        if m["step"] >= 1:
            yield "vs-raw", k, f"raw@{s}"
            for guided in ("optix", "oidn"):
                if k != f"{guided}/single@{s}":
                    yield "vs-" + guided, k, f"{guided}/single@{s}"


def comparisons(quality, controls, methods):
    """Build paired observation rows and scene-level estimates for each endpoint."""
    records = {
        (v["reference"], v["parent"], v["repeat"], v["key"]): v for v in [*quality, *controls]
    }
    assert len(records) == len(quality) + len(controls)
    rows = []
    groups = defaultdict(list)
    for kind, key, baseline in pairs(methods):
        spp = methods[key]["spp"]
        x, y = key.split("@")[0], baseline.split("@")[0]
        for ref, p, r in product(REFS, C["parents"], C["repeats"]):
            a = records.get((ref, p, r, key))
            b = records.get((ref, p, r, baseline))
            if a is None or b is None:
                continue
            same = a["input_sha256"] == b["input_sha256"]
            if kind in ("penalty", "loop-vs-identical-first"):
                assert same
            if kind == "penalty":
                for field in (
                    "step",
                    "c_sha256",
                    "guide_sha256",
                    "sigma_255",
                    "rho",
                    "model",
                    "checkpoint",
                ):
                    assert a[field] == b[field]
            meta = dict(
                reference=ref,
                contrast=kind,
                candidate=x,
                baseline=y,
                spp=spp,
                parent=p,
                repeat=r,
                same_input=same,
                seed_a=a["seeds"],
                seed_b=b.get("seeds", a["seeds"]),
            )
            for field in MEASURES:
                v, u = a.get(field), b.get(field)
                meta[field + "_a"] = v
                meta[field + "_b"] = u
                meta[field + "_delta"] = v - u if u is not None else None
            rows.append(meta)
            for axis in (str(spp), "both"):
                groups[ref, kind, x, y, axis].append(meta)
    effects = []
    for (ref, kind, x, y, axis), vals in sorted(groups.items()):
        byparent = defaultdict(list)
        for row in vals:
            byparent[row["parent"]].append(row)
        names = sorted(p for p, v in byparent.items() if len(v) == (6 if axis == "both" else 3))
        if not names:
            continue
        subset = [v for p in names for v in byparent[p]]
        for field in MEASURES:
            if subset[0][field + "_b"] is None:
                continue

            def summarize(cases, arm):
                """Reduce time and error with their respective repeat rules."""
                if field != "total_s":
                    return mean(cases, field + arm)
                # Take seed medians within each spp *before* averaging spp.
                return float(
                    np.mean(
                        [
                            np.median([r[field + arm] for r in cases if r["spp"] == s])
                            for s in sorted({r["spp"] for r in cases})
                        ]
                    )
                )

            av = np.array([summarize(byparent[p], "_a") for p in names])
            bv = np.array([summarize(byparent[p], "_b") for p in names])
            obs = np.array([v[field + "_delta"] for v in subset])
            effects.append(
                dict(
                    reference=ref,
                    contrast=kind,
                    candidate=x,
                    baseline=y,
                    spp=axis,
                    metric=field,
                    parents=len(names),
                    observations=len(obs),
                    paired_inputs=sum(v["same_input"] for v in subset),
                    same_input=all(v["same_input"] for v in subset),
                    complete=len(names) == 10,
                    obs_wins=int(sum(obs < -C["tie"])),
                    obs_ties=int(sum(abs(obs) <= C["tie"])),
                    obs_losses=int(sum(obs > C["tie"])),
                    worst_parent=names[int(np.argmax(av - bv))],
                    **paired(av, bv),
                )
            )
    return rows, effects


def sensitivity(effects):
    """Check quality conclusions against individual scoring references."""
    index = {}
    for r in effects:
        if r["metric"] == "total_s":
            continue
        key = tuple(r[k] for k in ("contrast", "candidate", "baseline", "spp", "metric"))
        index.setdefault(key, {})[r["reference"]] = r["delta"]
    sign = lambda z: 1 if z > C["tie"] else -1 if z < -C["tie"] else 0
    return [
        dict(
            contrast=k[0],
            candidate=k[1],
            baseline=k[2],
            spp=k[3],
            metric=k[4],
            **v,
            change=len(set(map(sign, v.values()))) > 1,
            reversal=min(v.values()) < -C["tie"] and max(v.values()) > C["tie"],
        )
        for k, v in index.items()
    ]


def cost_breakdown(trials, methods):
    """Diagnostic only. Reduce each component separately without mixing timed runs."""
    points = defaultdict(lambda: defaultdict(list))
    for r in trials:
        points[r["parent"], r["key"]][r["repeat"]].append(r)
    components = (
        "total_s",
        "render_s",
        "non_render_s",
        "denoiser_s",
        "setup_s",
        "solver_sync_s",
        "stats_s",
        "maps_s",
        "copy_s",
        "weight_s",
    )
    values = {}
    for (p, k), seeds in points.items():
        assert len(seeds) == 3 and all(len(rep) == 3 for rep in seeds.values())
        for metric in components:

            def value(row):
                """Derive non-render time from a single trial before aggregating that component."""
                return row["total_s"] - row["render_s"] if metric == "non_render_s" else row[metric]

            values[p, k, metric] = float(
                np.median([np.median([value(r) for r in rep]) for rep in seeds.values()])
            )
    for kind, k, b in pairs(methods):
        if kind not in ("penalty", "loop-vs-standalone"):
            continue
        parents = [p for p in C["parents"] if (p, k) in points and (p, b) in points]
        if not parents:
            continue
        for field in components:
            x = np.array([values[p, k, field] for p in parents])
            y = np.array([values[p, b, field] for p in parents])
            for p, v, w in zip(parents, x, y):
                yield dict(
                    candidate=k,
                    baseline=b,
                    metric=field,
                    parent=p,
                    candidate_s=v,
                    baseline_s=w,
                    delta_s=v - w,
                    delta_lo=None,
                    delta_hi=None,
                )
            if len(parents) == 10:
                lo, hi = ci((x - y)[draws(len(x))].mean(1))
                yield dict(
                    candidate=k,
                    baseline=b,
                    metric=field,
                    parent="ALL",
                    candidate_s=x.mean(),
                    baseline_s=y.mean(),
                    delta_s=(x - y).mean(),
                    delta_lo=lo,
                    delta_hi=hi,
                )


def analyze(combined, out=OUT):
    """Build the quality, timing, frontier and sensitivity tables for this run."""
    methods = read_json(OUT / "execution-plan.json")["methods"]
    parents = reduce_seeds(combined["quality"])
    total = aggregate(parents)
    table = {**parents, **total}
    budgets, front = compute_budgets(table)
    pairs0, effects = comparisons(combined["quality"], combined["first"], methods)
    for name, values in [
        ("quality", list(parents.values())),
        ("summary", list(total.values())),
        ("equivalent-spp", list(equivalences(table))),
        ("budgets", budgets),
        ("frontier", front),
        ("budget-summary", budget_summary(table, budgets)),
        ("paired", pairs0),
        ("effects", effects),
        ("reference-sensitivity", sensitivity(effects)),
        ("component-comparisons", list(cost_breakdown(combined["timings"], methods))),
    ]:
        if values:
            save_csv(out / (name + ".csv"), values)
        print(name, len(values), flush=True)
    return table
