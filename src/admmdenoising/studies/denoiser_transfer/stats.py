"""Paired reductions, shared parent bootstrap and directional rules for E06."""

from functools import lru_cache

import numpy as np

from .plan import CFG

METRICS = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "highlight_rmse",
    "dim_bias",
    "highlight_bias",
    "lost_highlights",
    "output_over_n",
    "total_s",
    "raw_rgb_rmse",
    "changed_n",
    "changed_highlight_n",
    "denoiser_s",
    "dominance_s",
    "variance_s",
    "pooled_s",
    "flat_s",
    "setup_s",
    "preprocessing_s",
    "conditioning_s",
    "weight_s",
    "inference_s",
    "pooled_scale_s",
    "flat_scale_s",
)
BASE = 8
REFS = ("mean", "A", "B")
EPS = CFG["tie"]


def parent_groups(entries):
    """Preserve the paired row order. Equal repeat and spp counts are checked."""
    parents = sorted({r["parent"] for r in entries})
    keys = {(r["parent"], r["spp"], r["repeat"]): i for i, r in enumerate(entries)}
    assert len(keys) == len(entries) == len(parents) * 6
    return parents, np.array(
        [[[keys[p, s, r] for r in (1, 2, 3)] for s in (8, 32)] for p in parents]
    )


def subsets(entries):
    """Yield indices for the full split and each scene family."""
    parents, idx = parent_groups(entries)
    families = np.array([entries[i]["family"] for i in idx[:, 0, 0]])
    all_ids = np.arange(len(idx))
    yield "all", "all", all_ids
    for name in sorted(set(families)):
        yield "family", str(name), all_ids[families == name]
    for i, name in enumerate(parents):
        yield "parent", name, [i]


def balances(entries):
    """Keep repeat and sample axes matched when selecting a reporting group."""
    parents, idx = parent_groups(entries)
    for scope, name, ids in subsets(entries):
        for spp, columns in ((0, slice(None)), (8, slice(0, 1)), (32, slice(1, 2))):
            yield scope, name, spp, idx[ids, columns, :]


def win_counts(delta):
    """Count improvements, ties and regressions using the declared tolerance."""
    wins = (delta < -EPS).sum(0)
    losses = (delta > EPS).sum(0)
    return wins, len(delta) - wins - losses, losses


@lru_cache(None)
def bootstrap_weights(n):
    """Convert sampled scene IDs to a reusable matrix of bootstrap weights."""
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    ids = rng.integers(n, size=(CFG["bootstrap"]["draws"], n))
    return np.array([(ids == k).sum(1) for k in range(n)], dtype=float).T / n


def interval(a, b):
    """Methods share the same resampled parents. Input shape is parents × comparisons."""
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    n, p = a.shape
    weights = bootstrap_weights(n)
    output = np.empty((4, p))
    for j in range(0, p, 64):
        ix = slice(j, j + 64)
        x = weights @ a[:, ix]
        y = weights @ b[:, ix]
        output[:2, ix] = np.quantile(x - y, [0.025, 0.975], axis=0)
        val = np.full_like(x, np.nan)
        np.divide(x, y, out=val, where=y != 0)
        if np.isfinite(val).all():
            output[2:, ix] = np.quantile(100 * (1 - val), [0.025, 0.975], axis=0)
        else:
            output[2:, ix] = np.nan
            for k in np.flatnonzero(np.isfinite(val).any(0)):
                output[2:, j + k] = np.nanquantile(100 * (1 - val[:, k]), [0.025, 0.975])
    return output


def verdict(delta, lo, hi):
    """Distinguish a directional difference from one whose interval excludes zero."""
    if abs(delta) <= EPS:
        return "tie"
    if delta < 0:
        return "improved" if hi < 0 else "lower, uncertain"
    return "regressed" if lo > 0 else "higher, uncertain"


def transfer_vote(rows):
    """Count independent denoiser families with complete audit coverage and lower error."""
    eligible = [
        r
        for r in rows
        if r["status"] == "complete" and r["observations"] == 120 and r["parents"] == 20
    ]
    # A family contributes one vote even when several adapters implement it.
    assert len(set(r["family"] for r in eligible)) == len(eligible)
    count = len(eligible)
    win = sum(float(r["delta_q"]) < -EPS for r in eligible)
    loss = sum(float(r["delta_q"]) > EPS for r in eligible)
    intervals = sum(float(r["hi_delta_q"]) < 0 for r in eligible)
    decision = (
        "unassessed"
        if count < 2
        else "directional criterion failed"
        if win < 2
        else "directional signal, cross-family evidence uncertain"
        if intervals < 2
        else "directional signal with interval support"
    )
    return dict(
        eligible=count,
        positive=win,
        negative=loss,
        tied=count - win - loss,
        intervals_below_zero=intervals,
        decision=decision,
    )


def pair_values(data, cols, definitions):
    """Align candidate and baseline scores for every registered comparison.

    Input axes are observation, physical method and metric. Multiple control IDs denote
    shuffle realizations whose scores are averaged within each observation. For an
    interaction, subtract each side's own control first so the final difference compares two
    effects.
    """
    left = np.empty((len(data), len(definitions), BASE))
    right = np.empty_like(left)
    spread = {}
    for j, p in enumerate(definitions):
        a = [cols[k] for k in p["candidate"]]
        b = [cols[k] for k in p["baseline"]]
        left[:, j] = data[:, a, :BASE].mean(1)
        right[:, j] = data[:, b, :BASE].mean(1)
        if len(b) > 1:
            assert len(b) == 5
            vals = data[:, b, :BASE]
            spread[j] = (vals.min(1), vals.max(1))
        if p["interaction"]:
            x, y = p["interaction"]
            left[:, j] -= data[:, cols[x], :BASE]
            right[:, j] -= data[:, cols[y], :BASE]
    return left, right, spread


def gains(a, b):
    """Express candidate error reduction as a percentage of baseline error."""
    val = np.full_like(a, np.nan)
    np.divide(a, b, out=val, where=b != 0)
    return 100 * (1 - val)
