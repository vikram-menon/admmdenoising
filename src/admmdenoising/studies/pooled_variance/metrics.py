"""Scoring-only masks. All method inputs and their estimation are elsewhere."""

import csv
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import LUMA


def save_csv(path, rows):
    """Write score records under a common column schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    rows = iter(rows)
    first = next(rows)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)
    tmp.replace(path)


def rms(a):
    """Return RMS for a populated region and leave empty regions undefined."""
    return float(np.sqrt(np.mean(np.square(a, dtype=float)))) if a.size else None


def hdr(y, t):
    """Identify high-radiance regions in the observation and target."""
    # The HDR transform clips channels individually. A single saturated channel matters even if
    # luminance remains below the white point.
    raw = y.max(-1) > 4
    target = t.max(-1) > 4
    lum = t @ LUMA
    energy = lum.sum()
    masks = dict(
        raw_over=raw,
        raw_under=~raw,
        target_over=target,
        target_under=~target,
        both_over=raw & target,
        input_only=raw & ~target,
        target_only=target & ~raw,
    )
    stats = dict(
        ref_energy_over_pct=float(100 * lum[target].sum() / energy) if energy else None,
        removed_pct=float(100 * (lum - np.minimum(t, 4) @ LUMA).sum() / energy) if energy else None,
    )
    for k, v in masks.items():
        stats[k + "_n"] = int(v.sum())
        stats[k + "_pct"] = float(v.mean() * 100)
    return stats, masks


def hdr_errors(delta, masks):
    """Measure prediction error within each fixed HDR mask."""
    sq = np.square(delta).mean(-1)
    return {
        k + "_rgb_rmse": float(np.sqrt(sq[v].mean())) if v.any() else None for k, v in masks.items()
    }


def observation(bundle, targets):
    """Prepare shared scoring masks and reference data for one noisy observation."""
    from admmdenoising.studies.sample_statistics.metrics import shadows

    depth = bundle["depth"]
    valid = bundle["valid"]
    assert (valid == (depth > 0)).all()
    y = bundle["beauty"].astype(float)
    lum = bundle["samples"] @ LUMA.astype(float)
    zero = (lum <= 1e-8).all(0)
    dom = lum.max(0) / np.maximum(lum.sum(0), 0.01 * len(lum))
    shade = shadows(bundle, targets)
    for ref, t in targets.items():
        light = t @ LUMA
        d = (y - t) @ LUMA
        tau = np.maximum(0.02, 0.5 * light)
        ok = np.abs(d) <= tau
        dim = light <= np.quantile(light, 0.25)
        highlight = light >= np.quantile(light, 0.99)
        dark = light <= 0.01
        variance = lum.var(axis=0, ddof=1)
        masks = dict(
            dim=dim,
            highlight=highlight,
            zero_miss=zero & ~dark,
            zero_dark=zero & dark,
            dark=dark,
            shadow=shade[ref],
            dim_low_variance=dim & (variance <= np.quantile(variance[dim], 0.25)),
        )
        sat, hm = hdr(y, t)
        stats = {k + "_n": int(m.sum()) for k, m in masks.items()}
        stats.update(
            raw_positive=int((d > tau).sum()),
            raw_negative=int((d < -tau).sum()),
            dim_negative=int((dim & (d < -tau)).sum()),
            dim_below=int((dim & (d < 0)).sum()),
            correct_dark=int((dark & ok).sum()),
            zero_n=int(zero.sum()),
            guide_valid_pct=float(valid.mean() * 100),
            dominance=float(dom.mean()),
            dominance_half_pct=float(100 * (dom >= 0.5).mean()),
            **{f"Y_p{k}": float(np.percentile(light, k)) for k in (1, 50, 99, 99.9)},
        )
        yield (
            ref,
            dict(
                t=t,
                raw=rms(y - t),
                stats=stats,
                regions=masks,
                hdr_stats=sat,
                hdr_masks=hm,
                tau=tau,
                ok=ok,
            ),
        )


def measure(ev, image, changed=None):
    """Compute linear, regional and HDR errors with optional preprocessing changes."""
    delta = image - ev["t"]
    err = delta @ LUMA
    rgb = rms(delta)
    if not np.isfinite(rgb):
        raise FloatingPointError("Nonfinite RGB metric")
    out = dict(
        rgb_rmse=rgb,
        q=rgb / ev["raw"] if ev["raw"] else None,
        raw_rgb_rmse=ev["raw"],
        zero_denominator=not ev["raw"],
        **ev["stats"],
    )
    for name, mask in ev["regions"].items():
        a = err[mask]
        out[name + "_rmse"] = rms(a)
        out[name + "_bias"] = float(a.mean()) if a.size else None
    hi = ev["regions"]["highlight"]
    out.update(
        changed_n=int(changed.sum()) if changed is not None else 0,
        changed_highlight_n=int((changed & hi).sum()) if changed is not None else 0,
        lost_highlights=int((hi & ev["ok"] & (err < -ev["tau"])).sum()),
    )
    return out, {**ev["hdr_stats"], **hdr_errors(delta, ev["hdr_masks"])}
