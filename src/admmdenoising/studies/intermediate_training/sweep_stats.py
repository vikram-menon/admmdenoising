"""Scene-balanced paired effects, bootstrap intervals, error tradeoffs and omissions."""

from itertools import product

import numpy as np

from .data import check
from .stats import benefit, counts, draw_matrix, effect_pp, gain, interval, sign
from .sweep_design import REFS, SEEDS, TIE, joint
from .sweep_grid import DEN, FIELDS, HIGH, NEUTRAL, SPPS, TOTALS, metrics, scale

DRAW = draw_matrix()
NAMES = ("q_delta", "rgb_delta", "q_gain", "rgb_gain")
VALUE_FIELDS = [
    k
    for k in FIELDS
    if k
    not in {
        *DEN.values(),
        "pixels",
        "dim_n",
        "highlight_n",
        "raw_rgb_rmse",
        "solver_s",
        "denoiser_s",
        "map_s",
        "total_s",
    }
]
ORDER = ("base", "candidate", "base2", "candidate2")


def delta(x):
    """Compute a paired difference or the extra loop benefit under mixed training."""
    return benefit(*x) if len(x) == 4 else x[1] - x[0]


def effects(x):
    """Operand axis first, arbitrary sample axes, q and RGB at the end."""
    p = x[..., :2]
    g = effect_pp(*p) if len(x) == 4 else gain(p[1], p[0])
    return np.concatenate((delta(p), g), axis=-1)


def point(x):
    """Name each effect in the summary vector."""
    return dict(zip(NAMES, effects(x), strict=True))


def compare(a, b):
    """Detect a reversal only when both effects exceed the tie tolerance."""
    return bool((a > TIE and b < -TIE) or (a < -TIE and b > TIE))


def direction(values, higher=False):
    """Count favorable, neutral and adverse changes."""
    w, t, l = counts(values, higher)
    return dict(wins=w, ties=t, losses=l)


def mean_spp(x, spp):
    # Last three dimensions are spp, repeat and metric.
    """Select one budget or give the two budgets equal weight."""
    v = x.mean(-2)
    return v.mean(-2) if spp == "both" else v[..., int(spp == "32"), :]


def summarize(grid):
    """Emit method scores by reference, sample budget and seed."""
    for name, data in grid.data.items():
        for r, spp in product(range(3), SPPS):
            x = data[r]
            for s in [-1, 0, 1, 2]:
                v = mean_spp(x.mean(0) if s == -1 else x[s], spp)
                yield dict(
                    method=name,
                    reference=REFS[r],
                    spp=spp,
                    training_seed="mean" if s == -1 else SEEDS[s],
                    **metrics(v.mean(0) * scale(60 if spp == "both" else 30)),
                )


def boot(parents):
    # Parents is operands x ten paired parents x metrics. E09's common draw weights.
    """Resample paired scene means with shared weights before calculating intervals."""
    sample = np.stack([DRAW @ x for x in parents[..., :2]])
    return interval(effects(sample))


def effect_row(c, p, ref, spp, seed):
    """Link point estimates and intervals to the comparison's selection policy."""
    vals = p.mean(1)
    est = effects(vals)
    # The selected operands stay fixed across resamples. These intervals describe scene variation
    # conditional on the fitted settings.
    lo, hi = boot(p)
    out = dict(
        **c.info,
        reference=ref,
        spp=spp,
        training_seed=seed,
        interval="conditional-fold"
        if c.held
        else "conditional-fit"
        if c.fitted or c.policy == "shuffle"
        else "fixed",
    )
    for j, n in enumerate(ORDER):
        for k, name in enumerate(("q", "rgb")):
            out[n + "_" + name] = vals[j, k] if j < len(vals) else None
    for j, n in enumerate(NAMES):
        out[n] = est[j]
        out[n + "_lo"], out[n + "_hi"] = lo[j], hi[j]
    return out


def method_effects(grid, c, x):
    # x is operands, ref, seed, parent, spp, repeat, metric
    """Reduce matched operands across references and sample budgets."""
    for j, r in enumerate(REFS):
        for spp in SPPS:
            v = x[:, j].mean(1)
            p = mean_spp(v, spp)
            row = effect_row(c, p, r, spp, "mean")
            dif = effects(p)
            obs = effects(v if spp == "both" else v[:, :, int(spp == "32")])
            for a, k in enumerate(NAMES):
                higher = c.interaction or a >= 2
                d = dif[:, a]
                w = int(np.argmin(d) if higher else np.argmax(d))
                row.update({k + "_" + name: val for name, val in direction(d, higher).items()})
                row.update(
                    {
                        k + "_obs_" + name: val
                        for name, val in direction(obs[..., a], higher).items()
                    }
                )
                row.update(
                    {
                        k + "_worst_parent": grid.parents[w],
                        k + "_worst": d[w],
                        k + "_parent_sd": np.std(d, ddof=1),
                    }
                )
            yield row


def seed_effects(c, x):
    """Repeat each comparison separately for the three fitted model pairs."""
    for i, s in enumerate(SEEDS):
        yield effect_row(c, mean_spp(x[:, 0, i], "both"), "mean", "both", s)


def seed_consistency(c, x):
    """Measure directional agreement across training seeds."""
    for j, ref in enumerate(REFS):
        for spp in SPPS:
            v = mean_spp(x[:, j], spp).mean(2)
            e = effects(v)
            values = dict(zip(NAMES, e.T, strict=True))
            d = delta(v) * scale(60 if spp == "both" else 30)
            values.update({k + "_delta": d[:, FIELDS.index(k)] for k in VALUE_FIELDS[2:]})
            for k, z in values.items():
                field = k.removesuffix("_delta")
                high = k.endswith("_gain") or ((field in HIGH) != c.interaction)
                count = direction(z, high)
                if field in NEUTRAL:
                    count.update(wins=None, losses=None)
                yield dict(
                    **c.info,
                    reference=ref,
                    spp=spp,
                    metric=k,
                    **{"seed_" + str(s): z[i] for i, s in enumerate(SEEDS)},
                    mean=np.mean(z),
                    sample_sd=np.std(z, ddof=1),
                    **count,
                )


def reference_checks(c, x):
    """Flag conclusions that depend on which reference supplied the target."""
    for spp in SPPS:
        for s in (-1, 0, 1, 2):
            v = mean_spp(x.mean(2) if s == -1 else x[:, :, s], spp).mean(2)
            d = delta(v) * scale(60 if spp == "both" else 30)
            values = dict(zip(NAMES, effects(v).T, strict=True))
            values.update({k + "_delta": d[:, FIELDS.index(k)] for k in VALUE_FIELDS[2:]})
            for k, z in values.items():
                signs = sign(z)
                yield dict(
                    contrast=c.name,
                    training_seed="mean" if s == -1 else SEEDS[s],
                    spp=spp,
                    metric=k,
                    mean=z[0],
                    A=z[1],
                    B=z[2],
                    A_reverses=compare(z[0], z[1]),
                    B_reverses=compare(z[0], z[2]),
                    any_reversal=bool(signs.min() < 0 < signs.max()),
                    tie_or_direction_change=bool(signs.min() != signs.max()),
                )


def pct(a, b):
    """Return percentage change only for a nonzero baseline."""
    return 100 * (a - b) / b if b != 0 else None


def artifact_rows(c, x):
    """Compare regional and display metrics for two-method contrasts."""
    if c.interaction:
        return
    for j, ref in enumerate(REFS):
        for spp in SPPS:
            p = mean_spp(x[:, j].mean(1), spp)
            n = 60 if spp == "both" else 30
            mult = scale(n)
            b, a = [metrics(v * mult) for v in p.mean(1)]
            differences = delta(p) * mult
            # Every delta uses paired whole-scene resampling. Counts are totals of
            # seed means. Rates divide summed counts by summed eligible pixels.
            lo, hi = interval(DRAW @ differences)
            for k in [*VALUE_FIELDS, *[v + "_rate" for v in DEN]]:
                event = k.removesuffix("_rate")
                den = DEN.get(event)
                i = FIELDS.index(event)
                if k.endswith("_rate"):
                    denom = DRAW @ (p[0, :, FIELDS.index(den)] * n)
                    l, h = (
                        interval((DRAW @ differences[:, i]) / denom)
                        if denom.min() > 0
                        else (None, None)
                    )
                else:
                    l, h = lo[i], hi[i]
                yield dict(
                    contrast=c.name,
                    reference=ref,
                    spp=spp,
                    metric=k,
                    reduction="ratio"
                    if k.endswith("_rate")
                    else "total"
                    if k in TOTALS
                    else "mean",
                    baseline=b[k],
                    candidate=a[k],
                    delta=a[k] - b[k],
                    lo=l,
                    hi=h,
                    change_pct=pct(a[k], b[k]),
                    eligible=b[den] if den else None,
                )


def flags(v):
    """Two aggregated operands. Compare changes on matched observed scores."""
    d = dict(zip(FIELDS, v[1] - v[0], strict=True))
    q, rm = d["q"], d["rgb_rmse"]
    suppression = d["persistent_pos"] < -TIE
    bright = d["output_pos"] < -TIE
    display = (d["psnr_db"], d["ssim"])
    return dict(
        q_better_rgb_worse=q < -TIE and rm > TIE,
        q_better_dim_worse=q < -TIE and d["dim_rmse"] > TIE,
        rgb_better_dim_worse=rm < -TIE and d["dim_rmse"] > TIE,
        persistent_down_new_up=suppression and d["new_pos"] > TIE,
        suppressed_lost_more=(suppression or bright) and d["lost_highlights"] > TIE,
        suppressed_highlight_mae_up=(suppression or bright) and d["highlight_mae"] > TIE,
        display_vs_q=any(compare(-x, q) for x in display),
        display_vs_rgb=any(compare(-x, rm) for x in display),
        q_better_new_up=q < -TIE and d["new_pos"] > TIE,
    )


def tradeoffs(grid, c, x):
    """Report quality and artifact changes together by evaluation group."""
    if c.interaction:
        return
    v = x[:, 0].mean(1)

    def classify(scope, name, a):
        """Attach the group identity to a paired estimate and its error flags."""
        yield dict(contrast=c.name, scope=scope, unit=name, **point(a), **flags(a))

    yield from classify("group", "both", mean_spp(v, "both").mean(1))
    for i, parent in enumerate(grid.parents):
        yield from classify("parent", parent, mean_spp(v[:, i], "both"))
    for i, e in enumerate(grid.dev):
        yield from classify("case", e["case"], v[:, i // 6, (i % 6) // 3, i % 3])


def subgroups(grid, c, x):
    """Summarize effects within the registered scene subsets."""
    v = x[:, 0].mean(1)
    families = sorted(set(grid.families))
    for spp in SPPS:
        p = mean_spp(v, spp)
        dist = [(name, [i], "parent") for i, name in enumerate(grid.parents)]
        dist += [
            (f, [i for i, g in enumerate(grid.families) if f == g], "family") for f in families
        ]
        for name, ix, level in dist:
            a = p[:, ix].mean(1)
            mult = scale(len(ix) * (6 if spp == "both" else 3))
            d = delta(a) * mult
            yield dict(
                contrast=c.name,
                level=level,
                name=name,
                parents=len(ix),
                spp=spp,
                base_q=a[0, 0],
                candidate_q=a[1, 0],
                base2_q=a[2, 0] if c.interaction else None,
                candidate2_q=a[3, 0] if c.interaction else None,
                **point(a),
                **{"delta_" + k: d[FIELDS.index(k)] for k in VALUE_FIELDS[2:]},
                **{
                    "pct_" + k: None
                    if c.interaction
                    else pct(a[1, FIELDS.index(k)], a[0, FIELDS.index(k)])
                    for k in VALUE_FIELDS[2:]
                },
            )


def paired(grid, c, x):
    """Retain per-observation differences for each fit and reference."""
    v = delta(x[..., :2]).reshape(3, 3, 60, 2)
    for j, r in enumerate(REFS):
        for i, s in enumerate(SEEDS):
            for k, e in enumerate(grid.dev):
                yield dict(
                    contrast=c.name,
                    reference=r,
                    training_seed=s,
                    case=e["case"],
                    q_delta=v[j, i, k, 0],
                    rgb_delta=v[j, i, k, 1],
                )


def omissions(grid):
    """Yield index sets that omit one fit or one parent at a time."""
    for i, s in enumerate(SEEDS):
        yield "seed", str(s), [k for k in range(3) if k != i], list(range(10))
    for i, p in enumerate(grid.parents):
        yield "parent", p, list(range(3)), [k for k in range(10) if k != i]


OMISSION_METRICS = (*NAMES, *[k + "_delta" for k in VALUE_FIELDS[2:]])


def diagnostic_values(v, n):
    """Combine error effects and artifact changes on their reporting scales."""
    d = delta(v) * scale(n)
    return [*effects(v), *[d[FIELDS.index(k)] for k in VALUE_FIELDS[2:]]]


def sensitivity(grid, c, x, choices, models):
    # Official full estimand uses all seeds. Holding fixed means the original
    # selected center or original set of cross-fitted assignments is retained.
    """Measure sensitivity to exclusions with fixed or refitted decisions."""
    full = diagnostic_values(mean_spp(x[:, 0].mean(1), "both").mean(1), 60)
    for kind, name, seeds, parents in omissions(grid):
        reduced = x[:, 0][:, seeds][:, :, parents]
        fixed = grid.schedule(c, choices, parents)
        for mode in ["fixed", "refit"] if c.fitted else ["fixed"]:
            settings = grid.schedule(c, models[name], parents) if mode == "refit" else fixed
            change = settings != fixed
            if change:
                reduced = grid.resolve(settings, parents)[:, 0][:, seeds]
            z = diagnostic_values(mean_spp(reduced.mean(1), "both").mean(1), 6 * len(parents))
            yield dict(
                contrast=c.name,
                omitted=kind,
                unit=name,
                mode=mode,
                settings_changed=change,
                **dict(zip(OMISSION_METRICS, z, strict=True)),
                **{
                    n + "_reversal": compare(a, b)
                    for n, a, b in zip(OMISSION_METRICS, full, z, strict=True)
                },
            )


def ranges(rows):
    """Summarize the span of effects under each omission scheme."""
    groups = {}
    for r in rows:
        groups.setdefault((r["contrast"], r["mode"], r["omitted"]), []).append(r)
    for (contrast, mode, kind), group in groups.items():
        check(len(group) == (10 if kind == "parent" else 3), contrast)
        row = dict(
            contrast=contrast,
            mode=mode,
            omitted=kind,
            refits_changed=sum(r["settings_changed"] for r in group),
        )
        for k in OMISSION_METRICS:
            row[k + "_min"] = min(r[k] for r in group)
            row[k + "_max"] = max(r[k] for r in group)
            row[k + "_reversals"] = "|".join(r["unit"] for r in group if r[k + "_reversal"])
        yield row


def joint_cases(grid, c, x, model_map):
    # The optimized policy uses each family's own center. Also give the comparison
    # to the scalar at the weighted center, which is a different baseline.
    """Compare a weighted solver against both scalar and one call on each scene."""
    if c.effect not in ("F-S", "P-S", "H-S") or c.kind not in ("solver", "placement"):
        return
    p = mean_spp(x[:, 0].mean(1), "both")
    one = mean_spp(grid.data[c.group + "/O"][0].mean(0), "both")
    for j, parent in enumerate(grid.parents):
        b, w = p[:, j, 0]
        q = one[j, 0]
        weighted = model_map[1][j]
        scalar = c.group + "/S@" + weighted.split("@")[1]
        match = grid.data[scalar][0, :, j, ..., 0].mean()
        yield dict(
            contrast=c.name,
            parent=parent,
            weighted=weighted,
            baseline=model_map[0][j],
            q_weighted=w,
            q_scalar=b,
            q_once=q,
            outcome=joint(w, b, q),
            same_center_scalar=scalar,
            same_center_q=match,
            same_center_outcome=joint(w, match, q),
        )


def joint_summary(rows):
    """Tally the joint win categories separately for each contrast."""
    for name in sorted({r["contrast"] for r in rows}):
        sel = [r for r in rows if r["contrast"] == name]
        check(len(sel) == len(set(r["parent"] for r in sel)) == 10, name)
        for col in ("outcome", "same_center_outcome"):
            tally = {
                k: sum(r[col] == k for r in sel)
                for k in ("both", "scalar_only", "once_only", "neither", "tie")
            }
            check(sum(tally.values()) == 10, name)
            yield dict(contrast=name, comparison=col, **tally)
