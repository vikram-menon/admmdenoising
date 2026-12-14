"""Paired, parent-balanced analysis. All resamples share the same ten parent IDs."""

import sys
from itertools import product

import numpy as np

from admmdenoising.paths import source_file

from .data import (
    CFG,
    REPORT,
    check,
    digest,
    entries,
    immutable,
    read_json,
    read_rows,
    sha256,
    stage,
    verify,
)
from .tables import table

SEEDS = CFG["seeds"]
REFS = CFG["references"]
SPP = ("both", "8", "32")
MODES = CFG["solvers"]
GROUPS = [d + "-" + a for d in CFG["distributions"] for a in CFG["arms"]]
METHODS = [g + "/" + m for g in GROUPS + ["frozen"] for m in MODES]
METRICS = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "highlight_mae",
    "highlight_rmse",
    "highlight_bias",
    "psnr_db",
    "ssim",
    "persistent_pos",
    "new_pos",
    "output_pos",
    "excess_pos",
    "new_excess_pos",
    "persistent_neg",
    "new_neg",
    "output_neg",
    "excess_neg",
    "new_excess_neg",
    "lost_highlights",
)
TOTALS = METRICS[9:] + (
    "eligible_highlights",
    "raw_pos",
    "raw_neg",
    "eligible_new_pos",
    "eligible_new_neg",
    "corrected_neg",
    "corrected_pos",
    "overcorrected_neg",
    "overcorrected_pos",
)
FIELDS = METRICS + tuple(k for k in TOTALS if k not in METRICS) + ("raw_rgb_rmse",)
TIE = CFG["tie"]


def comparisons():
    # First row is the prespecified raw-only single-call pair, followed by distribution controls.
    """Enumerate within-model loop effects and between-training comparisons."""
    rows = []

    def add(kind, a, b):
        """Record one ordered pair under its scientific question."""
        rows.append((kind, a, b))

    for dist in ("raw-only", "mixed"):
        add("conditioning", dist + "-spatial/single", dist + "-uniform/single")
    for arm in CFG["arms"]:
        for m in MODES:
            add("distribution", f"mixed-{arm}/{m}", f"raw-only-{arm}/{m}")
    for dist in ("raw-only", "mixed"):
        for m in ("firefly", "scalar"):
            add("conditioning", f"{dist}-spatial/{m}", f"{dist}-uniform/{m}")
    for g in GROUPS + ["frozen"]:
        for a, b in (("firefly", "single"), ("scalar", "single"), ("firefly", "scalar")):
            kind = "frozen control" if g == "frozen" else ("identity" if a == "scalar" else "loop")
            add(kind, g + "/" + a, g + "/" + b)
    for g in GROUPS:
        for m in MODES:
            add("pipeline", g + "/" + m, "frozen/" + m)
    check(len(rows) == len(set(rows)) == 39, "Contrast roster")
    return rows


def sign(x):
    """Classify signed differences with a tolerance around zero."""
    return np.where(x > TIE, 1, np.where(x < -TIE, -1, 0))


def counts(x, higher=False):
    """Count wins, ties and losses in the metric's preferred direction."""
    d = sign(np.asarray(x))
    if higher:
        d = -d
    return tuple(int((d == v).sum()) for v in (-1, 0, 1))


def draw_matrix():
    """Encode ten-scene bootstrap samples as rows of normalized frequencies."""
    idx = np.random.default_rng(CFG["bootstrap_seed"]).integers(0, 10, size=(CFG["draws"], 10))
    return np.eye(10, dtype=float)[idx].sum(1) / 10


def interval(x):
    """Take the middle 95 percent of the bootstrap distribution."""
    return np.percentile(x, [2.5, 97.5], axis=0)


def gain(a, b):
    """Express the candidate's error reduction relative to its own baseline."""
    check(np.all(np.asarray(b) > 0), "Nonpositive gain denominator")
    return 100 * (1 - np.asarray(a) / np.asarray(b))


def effect_pp(raw_once, raw_loop, mixed_once, mixed_loop):
    """Measure how mixed training changes the loop gain in percentage points.

    Each training arm supplies its own one-call baseline. For example, gains of 20 percent
    under raw training and 25 percent under mixed training give a five-point interaction.
    """
    return gain(mixed_loop, mixed_once) - gain(raw_loop, raw_once)


def benefit(raw_once, raw_loop, mixed_once, mixed_loop):
    """Subtract raw-only loop improvement from mixed-training improvement in error units."""
    return (mixed_once - mixed_loop) - (raw_once - raw_loop)


def case_axis(dev, spp):
    """Select complete scene blocks at one or both sample counts."""
    selected = [e for e in dev if spp == "both" or e["spp"] == int(spp)]
    keys = [(e["parent"], e["spp"], e["repeat"]) for e in selected]
    parents = sorted({e["parent"] for e in dev})
    check(
        len(parents) == 10
        and keys == list(product(parents, (8, 32) if spp == "both" else (int(spp),), (1, 2, 3))),
        "Unbalanced input",
    )
    return selected, parents


def balance(x):
    """Reduce repeats and budgets by scene, retaining separate fit and fit-averaged views."""
    b, n, p = x.shape
    check(n in (30, 60), "Incomplete cases")
    # Reshape only complete blocks. Each scene has three repeats per budget, regardless of the
    # number of fitted networks.
    y = x.reshape(b, 10, n // 30, 3, p)
    return y.mean(3).mean(2), y.mean(0).mean(2).mean(1)


def seed_row(base, name, values, higher=False, neutral=False):
    """Summarize agreement across the three matched training seeds."""
    check(len(values) == 3, "Three paired seeds")
    w, t, l = counts(values, higher)
    return dict(
        **base,
        effect=name,
        benefit="signed only" if neutral else ("positive" if higher else "negative"),
        seed_62026=values[0],
        seed_62027=values[1],
        seed_62028=values[2],
        mean=np.mean(values),
        sample_sd=np.std(values, ddof=1),
        improved=None if neutral else w,
        tied=t,
        worse=None if neutral else l,
        negative=counts(values)[0],
        positive=counts(values)[2],
    )


def index_scores():
    """Check and index both trained and frozen score tables."""
    idx = {}
    for file, expected in [
        ("artifact-metrics.csv.gz", 6480),
        ("frozen-artifact-metrics.csv.gz", 540),
    ]:
        n = 0
        for r in read_rows(REPORT / file):
            k = (r["method"], r["reference"], r["case"], int(r["training_seed"] or 0))
            check(k not in idx and r["status"] == "ok" and r["split"] == "dev-v2", k)
            idx[k] = np.array([float(r[a]) for a in FIELDS])
            n += 1
        check(n == expected, file)
    return idx


def seed_values(method):
    """Use one placeholder seed for the shared frozen prediction."""
    return [0] if method.startswith("frozen/") else SEEDS


def tensor(idx, method, ref, selected):
    """Align metric values on fit, observation and metric axes."""
    return np.array(
        [[idx[method, ref, e["case"], s] for e in selected] for s in seed_values(method)]
    )


def summary_row(method, ref, spp, s, x, parents):
    """Summarize scene errors and counts for one fit and reporting group."""
    means = x.mean(0)
    data = {k: means[i] * (len(x) if k in TOTALS else 1) for i, k in enumerate(FIELDS)}
    # Sums after training-seed averaging count each eligible pixel only once.
    for sign_name in ("pos", "neg"):
        for kind, den in (("new", "eligible_new_"), ("persistent", "raw_")):
            denom = data[den + sign_name]
            data[kind + "_" + sign_name + "_rate"] = (
                data[kind + "_" + sign_name] / denom if denom else None
            )
    data["lost_rate"] = (
        data["lost_highlights"] / data["eligible_highlights"]
        if data["eligible_highlights"]
        else None
    )
    return dict(
        method=method,
        reference=ref,
        spp=spp,
        training_seed=s,
        observations=len(x),
        parents=parents,
        pixels=65536 * len(x),
        **data,
    )


def stats(dev, idx):
    """Compute paired effects and training interactions with shared scene draws."""
    mat = draw_matrix()
    families = {e["parent"]: e["family"] for e in dev}
    check(len(families) == 10, "Dev parents")
    summaries, effects, artifacts, seed_info, per_parent, interactions = [], [], [], [], [], []
    paired, inter_cases, per_family, parent_summary, family_effects = [], [], [], [], []
    for ref, spp in product(REFS, SPP):
        selected, parents = case_axis(dev, spp)
        n = len(selected)
        family_index = {
            f: [i for i, p in enumerate(parents) if families[p] == f]
            for f in sorted(set(families.values()))
        }
        group = dict(reference=ref, spp=spp)
        xs = {m: tensor(idx, m, ref, selected) for m in METHODS}
        ps, ms, boots = {}, {}, {}
        for m, x in xs.items():
            ps[m], ms[m] = balance(x)
            boots[m] = mat @ ms[m][:, : len(METRICS)]
            for s, v in zip(seed_values(m), x, strict=True):
                if s:
                    summaries.append(summary_row(m, ref, spp, s, v, 10))
            summaries.append(
                summary_row(m, ref, spp, "mean" if x.shape[0] == 3 else "frozen", x.mean(0), 10)
            )
            for j, p in enumerate(parents):
                v = x.mean(0).reshape(10, n // 10, -1)[j]
                parent_summary.append(
                    dict(
                        parent=p,
                        family=families[p],
                        **summary_row(m, ref, spp, "mean" if x.shape[0] == 3 else "frozen", v, 1),
                    )
                )
            for f, ids in family_index.items():
                v = x.mean(0).reshape(10, n // 10, -1)[ids].reshape(-1, len(FIELDS))
                per_family.append(
                    dict(
                        family=f,
                        **summary_row(
                            m, ref, spp, "mean" if x.shape[0] == 3 else "frozen", v, len(ids)
                        ),
                    )
                )
        for kind, a, b in comparisons():
            title = a + " vs " + b
            base = dict(contrast=title, kind=kind, **group)
            aa, bb = xs[a], xs[b]
            # Frozen has a single stored value. Broadcast for paired comparisons only.
            bc = np.broadcast_to(bb, aa.shape)
            cases = aa - bc
            if spp == "both":
                for z, s in enumerate(seed_values(a)):
                    for i, e in enumerate(selected):
                        paired.append(
                            dict(
                                contrast=title,
                                kind=kind,
                                reference=ref,
                                case=e["case"],
                                parent=e["parent"],
                                family=e["family"],
                                spp=e["spp"],
                                repeat=e["repeat"],
                                training_seed=s or "frozen",
                                candidate=a,
                                baseline=b,
                                q_candidate=aa[z, i, 0],
                                q_baseline=bc[z, i, 0],
                                rgb_candidate=aa[z, i, 1],
                                rgb_baseline=bc[z, i, 1],
                                **{"delta_" + k: cases[z, i, j] for j, k in enumerate(METRICS)},
                            )
                        )
            seed_a, seed_b = ps[a].mean(1), np.broadcast_to(ps[b].mean(1), ps[a].mean(1).shape)
            ma, mb = ms[a].mean(0), ms[b].mean(0)
            delta = ma - mb
            boot_delta = boots[a] - boots[b]
            ci = interval(boot_delta)
            diff_parent = ms[a] - ms[b]
            for f, ids in family_index.items():
                values = diff_parent[ids].mean(0)
                ca, cb = ms[a][ids].mean(0), ms[b][ids].mean(0)
                family_effects.append(
                    dict(
                        **base,
                        family=f,
                        parents=len(ids),
                        q_gain_pct=gain(ca[0], cb[0]),
                        rgb_rmse_gain_pct=gain(ca[1], cb[1]),
                        **{
                            "delta_" + k: values[j] * (len(ids) * n // 10 if k in TOTALS else 1)
                            for j, k in enumerate(METRICS)
                        },
                    )
                )
            for j, p in enumerate(parents):
                per_parent.append(
                    dict(
                        **base,
                        parent=p,
                        family=families[p],
                        candidate_q=ms[a][j, 0],
                        baseline_q=ms[b][j, 0],
                        **{
                            "delta_" + k: diff_parent[j, i] * (n // 10 if k in TOTALS else 1)
                            for i, k in enumerate(METRICS)
                        },
                    )
                )
            out = {}
            for j, k in enumerate(METRICS):
                higher = k in ("ssim", "psnr_db")
                neutral = k in ("dim_bias", "highlight_bias")
                mult = n if k in TOTALS else 1
                vals = (seed_a[:, j] - seed_b[:, j]) * mult
                if len(vals) == 3:
                    seed_info.append(seed_row(base, "delta_" + k, vals, higher, neutral))
                if j < 2:
                    g = gain(ma[j], mb[j])
                    ci_g = interval(gain(boots[a][:, j], boots[b][:, j]))
                    w, t, l = counts(diff_parent[:, j])
                    ow, ot, ol = counts(cases.mean(0)[:, j])
                    worst = int(np.argmax(diff_parent[:, j]))
                    metric = dict(
                        candidate=ma[j],
                        baseline=mb[j],
                        delta=delta[j],
                        lo=ci[0, j],
                        hi=ci[1, j],
                        gain_pct=g,
                        gain_lo=ci_g[0],
                        gain_hi=ci_g[1],
                        wins=w,
                        ties=t,
                        losses=l,
                        obs_wins=ow,
                        obs_ties=ot,
                        obs_losses=ol,
                        worst_parent=parents[worst],
                        worst_delta=diff_parent[worst, j],
                    )
                    out.update({k + "_" + key: v for key, v in metric.items()})
                    if len(vals) == 3:
                        seed_info.append(
                            seed_row(base, k + "_gain_pct", gain(seed_a[:, j], seed_b[:, j]), True)
                        )
                else:
                    w, t, l = counts(diff_parent[:, j], higher)
                    artifacts.append(
                        dict(
                            **base,
                            metric=k,
                            aggregation="total" if k in TOTALS else "mean",
                            candidate=ma[j] * mult,
                            baseline=mb[j] * mult,
                            delta=delta[j] * mult,
                            lo=ci[0, j] * mult,
                            hi=ci[1, j] * mult,
                            benefit="signed only"
                            if neutral
                            else ("positive" if higher else "negative"),
                            wins=None if neutral else w,
                            ties=t,
                            losses=None if neutral else l,
                        )
                    )
            for z, s in enumerate(seed_values(a)):
                if not s:
                    continue
                one = {}
                for j, k in enumerate(("q", "rgb_rmse")):
                    delta_s = ps[a][z, :, j] - ps[b][0 if len(ps[b]) == 1 else z, :, j]
                    w, t, l = counts(delta_s)
                    ow, ot, ol = counts(cases[z, :, j])
                    worst = int(np.argmax(delta_s))
                    single = dict(
                        candidate=seed_a[z, j],
                        baseline=seed_b[z, j],
                        delta=seed_a[z, j] - seed_b[z, j],
                        lo=None,
                        hi=None,
                        gain_pct=gain(seed_a[z, j], seed_b[z, j]),
                        gain_lo=None,
                        gain_hi=None,
                        wins=w,
                        ties=t,
                        losses=l,
                        obs_wins=ow,
                        obs_ties=ot,
                        obs_losses=ol,
                        worst_parent=parents[worst],
                        worst_delta=delta_s[worst],
                    )
                    one.update({k + "_" + key: v for key, v in single.items()})
                effects.append(
                    dict(**base, training_seed=s, observations=n, candidate=a, baseline=b, **one)
                )
            effects.append(
                dict(
                    **base,
                    training_seed="mean" if len(aa) == 3 else "frozen",
                    observations=n,
                    candidate=a,
                    baseline=b,
                    **out,
                )
            )
        for c in CFG["arms"]:
            names = [
                d + "-" + c + "/" + m for d in ("raw-only", "mixed") for m in ("single", "firefly")
            ]
            common = dict(contrast="mixed interaction/" + c, kind="interaction", **group)
            seed_scores = np.stack([ps[m][:, :, :2].mean(1) for m in names], axis=1)
            points = np.stack([ms[m][:, :2].mean(0) for m in names])
            draws = [boots[m][:, :2] for m in names]
            ci = interval(benefit(*draws))
            pp_ci = interval(effect_pp(*(d[:, 0] for d in draws)))
            diffs = benefit(*(xs[m][:, :, :2] for m in names))
            parent_interaction = benefit(*(ms[m][:, :2] for m in names))
            if spp == "both":
                for z, s in enumerate(SEEDS):
                    for i, e in enumerate(selected):
                        inter_cases.append(
                            dict(
                                conditioning=c,
                                reference=ref,
                                training_seed=s,
                                case=e["case"],
                                family=e["family"],
                                spp=e["spp"],
                                repeat=e["repeat"],
                                q=diffs[z, i, 0],
                                rgb_rmse=diffs[z, i, 1],
                            )
                        )
            for j, k in enumerate(("q", "rgb_rmse")):
                seed_info.append(
                    seed_row(common, k + "_extra_benefit", diffs[:, :, j].mean(1), True)
                )
            seed_info.append(
                seed_row(
                    common,
                    "G_mixed_minus_raw_pp",
                    effect_pp(*(seed_scores[:, j, 0] for j in range(4))),
                    True,
                )
            )
            for s, v in zip(SEEDS + ["mean"], [*seed_scores, points], strict=True):
                mean = s == "mean"
                values = {}
                for j, k in enumerate(("q", "rgb_rmse")):
                    for pos, kind in enumerate(
                        ("raw_once", "raw_firefly", "mixed_once", "mixed_firefly")
                    ):
                        values[k + "_" + kind] = v[pos, j]
                    values[k + "_extra_benefit"] = benefit(*v[:, j])
                    values[k + "_lo"] = ci[0, j] if mean else None
                    values[k + "_hi"] = ci[1, j] if mean else None
                    u = (
                        parent_interaction[:, j]
                        if mean
                        else diffs[SEEDS.index(s), :, j].reshape(10, -1).mean(1)
                    )
                    w, t, l = counts(u, True)
                    values.update({k + "_wins": w, k + "_ties": t, k + "_losses": l})
                interactions.append(
                    dict(
                        conditioning=c,
                        **group,
                        training_seed=s,
                        observations=n,
                        **values,
                        G_raw_pct=gain(v[1, 0], v[0, 0]),
                        G_mixed_pct=gain(v[3, 0], v[2, 0]),
                        G_mixed_minus_raw_pp=effect_pp(*v[:, 0]),
                        pp_lo=pp_ci[0] if mean else None,
                        pp_hi=pp_ci[1] if mean else None,
                    )
                )
    return {
        "summary.csv": summaries,
        "effects.csv": effects,
        "artifact-effects.csv": artifacts,
        "paired.csv.gz": paired,
        "parent-effects.csv.gz": per_parent,
        "by-family.csv.gz": per_family,
        "parent-summary.csv.gz": parent_summary,
        "family-effects.csv.gz": family_effects,
        "training-interactions.csv": interactions,
        "interaction-cases.csv.gz": inter_cases,
        "seed-consistency.csv": seed_info,
        "frozen-comparisons.csv": [r for r in effects if r["kind"] == "pipeline"],
    }


def sensitivity(tables):
    """Track conclusions across the mean and individual reference streams."""
    d = {}

    def add(title, spp, ref, k, v, seed):
        """Group the same effect across references while keeping its seed and budget fixed."""
        d.setdefault((title, spp, k, seed), {})[ref] = v

    for r in tables["effects.csv"]:
        for k in ("q", "rgb_rmse"):
            add(r["contrast"], r["spp"], r["reference"], k, r[k + "_delta"], r["training_seed"])
    for r in tables["artifact-effects.csv"]:
        add(
            r["contrast"],
            r["spp"],
            r["reference"],
            r["metric"],
            r["delta"],
            "frozen" if r["kind"] == "frozen control" else "mean",
        )
    for r in tables["seed-consistency.csv"]:
        k = r["effect"]
        if k.startswith("delta_") and k[6:] not in ("q", "rgb_rmse"):
            for s in SEEDS:
                add(r["contrast"], r["spp"], r["reference"], k[6:], r["seed_" + str(s)], s)
    for r in tables["training-interactions.csv"]:
        for k in ("q_extra_benefit", "rgb_rmse_extra_benefit", "G_mixed_minus_raw_pp"):
            add(
                "mixed interaction/" + r["conditioning"],
                r["spp"],
                r["reference"],
                k,
                r[k],
                r["training_seed"],
            )
    for (title, spp, k, s), values in d.items():
        a = sign(np.array([values[r] for r in REFS]))
        yield dict(
            contrast=title,
            spp=spp,
            metric=k,
            training_seed=s,
            **values,
            sign_reversal=bool(a.min() < 0 < a.max()),
            tie_or_sign_change=bool(a.min() != a.max()),
        )


def main():
    """Export verified development summaries and their reference sensitivity."""
    dev = entries("dev-v2")
    plan = stage(
        "analysis",
        [source_file("e09_stats.py"), source_file("e09_tables.py")],
        inputs={
            f: sha256(REPORT / f)
            for f in (
                "artifact-metrics.csv.gz",
                "frozen-artifact-metrics.csv.gz",
                "coverage.json",
                "model-registry.json",
            )
        },
        bootstrap=digest(draw_matrix()),
        parents=sorted({e["parent"] for e in dev}),
        comparisons=[list(v) for v in comparisons()],
        metrics=list(METRICS),
        sums=list(TOTALS),
    )
    result = stats(dev, index_scores())
    result["reference-sensitivity.csv.gz"] = list(sensitivity(result))
    records = {}
    for name, rows in result.items():
        records[name] = dict(rows=len(rows), sha256=table(name, rows))
        print(name, len(rows), flush=True)
    immutable(REPORT / "analysis.json", dict(plan=plan, records=records))


if __name__ == "__main__":
    main()
