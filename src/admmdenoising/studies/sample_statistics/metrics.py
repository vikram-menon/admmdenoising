"""E03 scoring only. Every mask uses the current scoring target and original observation."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.stats import rankdata

from admmdenoising.core.metrics import HDRMetrics, rms
from admmdenoising.core.weights import LUMA

from .maps import neighbors, rgb2


def shadows(bundle, targets):
    """Darker member of a qualifying pair, counted only once per image."""
    lum = {k: v @ LUMA for k, v in targets.items()}
    out = {k: np.zeros_like(y, bool) for k, y in lum.items()}
    for a, b, ok in neighbors(*(bundle[k] for k in ("normal", "depth", "albedo"))):
        for k, y in lum.items():
            out[k][a] |= ok & (y[b] - y[a] > 0.02) & (y[b] >= 2 * y[a])
    return out


def region(e, mask):
    """Measure signed and squared luminance errors or return empty-region markers."""
    a = e[mask]
    if not a.size:
        return dict(n=0, bias=None, rmse=None, positive=None, positive_mean=None, bright=None)
    return dict(
        n=a.size,
        bias=float(a.mean()),
        rmse=rms(a),
        positive=int((a > 0).sum()),
        positive_mean=float(np.maximum(a, 0).mean()),
        bright=int((a > 0.02).sum()),
    )


class Scoring:
    """Reuse one target's error masks across all estimator variants."""

    def __init__(self, target, bundle, fixed, shadow, zero):
        """Cache raw residuals, thresholds and scoring regions for the current target."""
        self.metric = m = HDRMetrics(target, bundle["samples"], fixed)
        self.raw = bundle["beauty"].astype(float)
        self.raw_error = (self.raw - target) @ LUMA
        self.raw_pos = self.raw_error > m.outlier_threshold
        self.raw_neg = self.raw_error < -m.outlier_threshold
        self.ok = ~self.raw_pos & ~self.raw_neg
        self.raw_mse = rgb2(self.raw, target)
        self.raw_rmse = rms(self.raw - target)
        dark = m.luma <= 0.01
        self.masks = dict(
            dim=m.dim,
            dim_low_variance=m.dim_low_variance,
            highlight=m.highlight,
            zero_miss=zero & ~dark,
            zero_dark=zero & dark,
            dark=dark,
            shadow=shadow,
            lowvar_miss=m.dim_low_variance & (self.raw_error < 0),
            correct_dark=dark & self.ok,
        )
        self.counts = {k + "_n": int(mask.sum()) for k, mask in self.masks.items()}
        self.counts.update(
            raw_positive=int(self.raw_pos.sum()),
            raw_negative=int(self.raw_neg.sum()),
            eligible_highlights=int((m.highlight & self.ok).sum()),
        )

    def measure(self, image, extras):
        """Compute global and regional errors and optionally retain pixel-level changes."""
        m = self.metric
        diff = image.astype(float) - m.reference
        e = diff @ LUMA
        pred = rms(diff)
        pos, neg = e > m.outlier_threshold, e < -m.outlier_threshold
        lost = self.ok & m.highlight & neg
        new = ~self.raw_pos & pos
        result = dict(
            raw_rgb_rmse=self.raw_rmse,
            rgb_rmse=pred,
            q=pred / self.raw_rmse if self.raw_rmse else None,
            luminance_rmse=rms(e),
            bias=float(e.mean()),
            bright_outliers=int(pos.sum()),
            surviving=int((pos & self.raw_pos).sum()),
            new_positive=int(new.sum()),
            new_negative=int((neg & ~self.raw_neg).sum()),
            negative_overshoot=int((neg & self.raw_pos).sum()),
            negative_to_positive=int((pos & self.raw_neg).sum()),
            lost_highlights=int(lost.sum()),
        )
        for name in ("dim", "dim_low_variance", "highlight"):
            x = e[self.masks[name]]
            result[name + "_bias"], result[name + "_rmse"] = float(x.mean()), rms(x)
        extra = {}
        if extras:
            for name in ("zero_miss", "zero_dark", "dark", "shadow", "lowvar_miss", "correct_dark"):
                extra.update({name + "_" + k: v for k, v in region(e, self.masks[name]).items()})
        assert result["new_positive"] + result["surviving"] == result["bright_outliers"]
        if not np.isfinite(pred):
            raise FloatingPointError("Nonfinite RMSE")
        return result, extra, e, new, lost, np.square(diff).mean(-1)


def subgroups(cache, record, evaluators, case, est):
    """Only called after predictions are frozen. Masks are identical across methods."""
    by_id = {
        (r["setting"], r["control"]): r for r in record["rows"] if r["section"] == "estimators"
    }
    out = defaultdict(list)
    f = cache[record["aliases"]["score/firefly"]]
    for sid, (model, k, rho, sigma) in est["settings"].items():
        g = cache[record["aliases"][f"score/{model}/disagreement"]]
        blocks = {(a, b): ((f >= 0.5) == a) & ((g >= 0.5) == b) for a in (0, 1) for b in (0, 1)}
        sparse = {}
        for p in est["sparse_percent"]:
            active = cache[record["aliases"][f"score/sparse-{p}"]] > 0
            near = maximum_filter(active, size=5, mode="constant") & ~active
            sparse[p] = dict(inside=active, outside=~active, near=near, far=~active & ~near)
        methods = ["direct", "scalar", "firefly", "disagreement", "firefly-times-disagreement"]
        for p in sparse:
            methods.extend(
                f"{w}-{p}" for w in ("sparse-centered", "sparse-one-sided", "sparse-mean")
            )
        for ref, ev in evaluators.items():
            direct = cache[by_id[sid, "direct"]["pid"]]
            mse_d = rgb2(direct, ev.metric.reference)
            for name in methods:
                row = by_id[sid, name]
                img = cache[row["pid"]]
                error = img - ev.metric.reference
                mse = np.square(error).mean(-1)
                e = error @ LUMA
                new = ~ev.raw_pos & (e > ev.metric.outlier_threshold)
                lost = ev.ok & ev.metric.highlight & (e < -ev.metric.outlier_threshold)
                meta = dict(case=case, setting=sid, reference=ref, control=name)

                def stats(mask):
                    """Count eligible pixels and summarize their errors."""
                    n = int(mask.sum())
                    return dict(
                        n=n,
                        raw_rgb_rmse=float(np.sqrt(ev.raw_mse[mask].mean())) if n else None,
                        direct_rgb_rmse=float(np.sqrt(mse_d[mask].mean())) if n else None,
                        rgb_rmse=float(np.sqrt(mse[mask].mean())) if n else None,
                        bias=float(e[mask].mean()) if n else None,
                        new_positive=int((new & mask).sum()),
                        highlights=int((ev.metric.highlight & mask).sum()),
                        lost_highlights=int((lost & mask).sum()),
                    )

                if not name.startswith("sparse"):
                    for (a, b), mask in blocks.items():
                        out["quadrants"].append(dict(**meta, high_F=a, high_G=b, **stats(mask)))
                if name in ("direct", "scalar", "firefly") or name.startswith("sparse"):
                    for p, areas in sparse.items():
                        if name.startswith("sparse") and not name.endswith("-" + str(p)):
                            continue
                        for zone, mask in areas.items():
                            out["sparse-regions"].append(
                                dict(**meta, p=p, zone=zone, **stats(mask))
                            )
    return out


def normalized_ranks(x):
    """Center and normalize tied ranks, leaving a constant field undefined."""
    v = rankdata(x.ravel(), method="average")
    v -= v.mean()
    norm = np.sqrt(np.sum(v * v))
    return v / norm if norm else None


def correlation(a, b):
    """Compute the rank correlation as a dot product of normalized rank vectors."""
    return float(np.sum(a * b)) if a is not None and b is not None else None


def top(x, perm):
    """Select the highest tenth of pixels using the supplied order to break ties."""
    # A stable sort preserves the seeded permutation within ties, avoiding a preference for pixels
    # near the top of the image.
    order = perm[np.argsort(-x.ravel()[perm], kind="stable")]
    mask = np.zeros(x.size, bool)
    mask[order[: int(np.ceil(x.size * 0.1))]] = True
    return mask


def description(x, prefix):
    """Describe a map's distribution under a unique column prefix."""
    q = np.quantile(x, [0, 0.5, 0.9, 1])
    return {
        prefix + k: float(v)
        for k, v in dict(
            min=q[0],
            median=q[1],
            p90=q[2],
            max=q[3],
            mean=x.mean(dtype=float),
            zero=(x == 0).mean(),
        ).items()
    }


def diagnostics(cache, record, evaluators, case, est):
    """Per-image diagnostics, before any scene reduction. Constant ranks stay undefined."""
    names = record["aliases"]
    rows, measures, wstats, split_rows = [], [], [], []
    f = cache[names["score/firefly"]]
    perm = np.random.default_rng(12026).permutation(f.size)
    baseline = {
        name: normalized_ranks(cache[names["score/" + name]])
        for name in ("firefly", "variance", "relative-variance")
    }
    ranks, tops, basic = {}, {}, {}
    for r in record["rows"]:
        if r["section"] != "estimators" or r["penalty"] == "direct":
            continue
        w = cache[r["wid"]]
        rho = est["settings"][r["setting"]][2]
        wstats.append(
            dict(
                case=case,
                setting=r["setting"],
                control=r["control"],
                weight_id=r["wid"],
                below_rho=float((w < rho).mean()),
                **description(w, "weight_"),
            )
        )
    for model, checks in record["split_checks"].items():
        direct = cache[
            names[
                "D/"
                + model
                + "/"
                + {"oidn": "guides", "1k-spatial": "positive"}.get(model, "uniform")
            ]
        ]
        for ref, ev in evaluators.items():
            raw_err = np.sqrt(ev.raw_mse)
            one_mse = rgb2(direct, ev.metric.reference)
            advantage = raw_err - np.sqrt(one_mse)
            benefit = ev.raw_mse - one_mse
            targets = dict(
                raw_error=raw_err,
                advantage=advantage,
                advantage_positive=np.maximum(advantage, 0),
                mse_advantage=benefit,
            )
            rr = {k: normalized_ranks(v) for k, v in targets.items()}
            tt = top(raw_err, perm)
            for score in (
                "firefly",
                "variance",
                "variance-firefly",
                "pooled-relative",
                "dark-deficit",
                "ess",
                "relative-variance",
                "disagreement",
                "firefly-times-disagreement",
                "split-advantage",
                *(f"sparse-{p}" for p in est["sparse_percent"]),
            ):
                suf = score if "score/" + score in names else model + "/" + score
                s, t = (cache[names[p + suf]] for p in ("score/", "raw/"))
                if suf not in basic:
                    ties = 1 - np.unique(t).size / t.size
                    basic[suf] = dict(
                        **description(t, "stat_"),
                        **description(s, "score_"),
                        raw_tied_fraction=float(ties),
                        score_tied_fraction=1 - np.unique(s).size / s.size,
                        clipped_fraction=float((s >= 1).mean()),
                        active_fraction=float((s > 0).mean()),
                        constant=bool(t.min() == t.max()),
                    )
                    ranks[suf] = normalized_ranks(s), normalized_ranks(t)
                    tops[suf] = top(s, perm), top(t, perm)
                rs, rt = ranks[suf]
                row = dict(case=case, reference=ref, model=model, score=score, **basic[suf])
                row.update(
                    {"spearman_" + k: correlation(rs, v) for k, v in {**rr, **baseline}.items()}
                )
                row.update({"stat_spearman_" + k: correlation(rt, v) for k, v in rr.items()})
                for i, (prefix, r) in enumerate((("", rs), ("stat_", rt))):
                    row[prefix + "top_decile_overlap"] = (
                        float((tops[suf][i] & tt).sum() / tt.sum()) if r is not None else None
                    )
                for m in ("lowvar_miss", "correct_dark", "zero_miss", "zero_dark"):
                    mask = ev.masks[m]
                    n = int(mask.sum())
                    row[m + "_n"] = n
                    row[m + "_score"] = float(s[mask].mean()) if n else None
                    row[m + "_raw_error"] = float(raw_err[mask].mean()) if n else None
                    row[m + "_advantage"] = float(advantage[mask].mean()) if n else None
                rows.append(row)
                if score == "split-advantage":
                    signed = (cache[names[f"aux/{model}/aU"]] + cache[names[f"aux/{model}/aV"]]) / 2
                    sr = normalized_ranks(signed)
                    split_rows.append(
                        dict(
                            case=case,
                            reference=ref,
                            model=model,
                            **checks,
                            signed_vs_advantage=correlation(sr, rr["advantage"]),
                            signed_vs_squared=correlation(sr, rr["mse_advantage"]),
                            clipped_vs_advantage=row["stat_spearman_advantage"],
                            clipped_vs_squared=row["stat_spearman_mse_advantage"],
                            positive_agreement_full=float(((signed > 0) == (benefit > 0)).mean()),
                        )
                    )
    return {"map-diagnostics": rows, "weights": wstats, "split-checks": split_rows}
