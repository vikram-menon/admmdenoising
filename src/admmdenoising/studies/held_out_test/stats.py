"""The fixed E10 paired analysis. All inference and model choice are upstream."""

import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .data import (
    ART,
    REFS,
    REP,
    SEEDS,
    C,
    Reader,
    checked,
    hashes,
    read,
    rows,
    state,
    table,
    write,
)
from .score import COUNTS, METRICS, REGIONS, SIGNS

F = "matched/frozen/k8/"
O = "matched/oidn/k8/"
S = "matched/1k-spatial/k8/"
FD = "frozen/single"
OD = "oidn/single"
SD = "1k-spatial/single"
OPT = "optix/single"
M = "mixed-spatial"
U = "mixed-uniform"
R = "raw-only-spatial"
RU = "raw-only-uniform"
ENDPOINTS = ("primary", "a", "b", "c", "d", "f")
PRIMARY = F + "firefly"
EPS = C["tolerance"]
SPP = ("both", "8", "32")
SCORES = ("q", "rgb_rmse")
SEED_NAMES = ["all", *map(str, SEEDS)]
KEEP = SCORES + tuple(REGIONS) + tuple(COUNTS)


def contrasts(winner):
    """Define candidate and baseline IDs for planned tests and descriptive comparisons."""
    items = {
        "primary": (PRIMARY, F + "scalar"),
        "a": (O + "firefly", O + "scalar"),
        "b": (M + "/firefly", U + "/firefly"),
        "c": (M + "/firefly", M + "/single"),
        "d": (winner, OD),
        "f": (R + "/single", RU + "/single"),
        "frozen-scalar-direct": (F + "scalar", FD),
        "frozen-weighted-direct": (PRIMARY, FD),
        "oidn-scalar-direct": (O + "scalar", OD),
        "oidn-weighted-direct": (O + "firefly", OD),
        "spatial-weighted-scalar": (S + "pooled", S + "scalar"),
        "spatial-scalar-direct": (S + "scalar", SD),
        "spatial-weighted-direct": (S + "pooled", SD),
        "optix-oidn": (OPT, OD),
        "frozen-weighted-oidn": (PRIMARY, OD),
        "frozen-weighted-optix": (PRIMARY, OPT),
        "spatial-weighted-oidn": (S + "pooled", OD),
        "mixed-spatial-oidn": (M + "/single", OD),
        "mixed-spatial-optix": (M + "/single", OPT),
        "mixed-conditioning-direct": (M + "/single", U + "/single"),
        "raw-conditioning-loop": (R + "/firefly", RU + "/firefly"),
    }
    for g in C["groups"]:
        if g != M:
            items[g + "-loop-direct"] = (g + "/firefly", g + "/single")
        items[g + "-direct-frozen"] = (g + "/single", FD)
        items[g + "-loop-frozen"] = (g + "/firefly", PRIMARY)
    for k in ("uniform", "spatial"):
        for s in ("single", "firefly"):
            items["mixed-raw-" + k + "-" + s] = (f"mixed-{k}/{s}", f"raw-only-{k}/{s}")
    for g in (FD, OD, SD, OPT, "bm3d/single", "drunet/single", PRIMARY):
        items[g.replace("/", "-") + "-raw"] = (g, "raw")
    assert len(set(items.values())) == len(items)
    return items


def trained(group):
    """Identify groups whose scores vary across training seeds."""
    return group.split("/")[0] in C["groups"]


@lru_cache(None)
def draws(n):
    """Reuse one deterministic set of scene resamples for equal-sized comparisons."""
    return np.random.default_rng(C["bootstrap"]["seed"]).integers(0, n, size=(10000, n))


def effect(a, b, parents):
    """Compare two methods using one matched value per parent scene.

    The signed difference is candidate minus baseline. Percentage gain reverses the sign so a
    reduction in error is positive. A zero baseline leaves the difference defined but prevents
    reporting a relative gain with a complete bootstrap interval.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape == (len(parents),) and np.isfinite([a, b]).all()
    d = a - b
    # Index both methods with the same scene draws. Recomputing the ratio within each draw
    # preserves covariance between their errors.
    i = draws(len(d))
    bs_a = a[i].mean(1)
    bs_b = b[i].mean(1)
    lb, ub = np.percentile(bs_a - bs_b, [2.5, 97.5])
    ratio = None
    lo = hi = None
    if b.mean() != 0 and (bs_b != 0).all():
        ratio = float(100 * (1 - a.mean() / b.mean()))
        lo, hi = np.percentile(100 * (1 - bs_a / bs_b), [2.5, 97.5]).tolist()
    return dict(
        candidate_mean=float(a.mean()),
        baseline_mean=float(b.mean()),
        delta=float(d.mean()),
        lower=float(lb),
        upper=float(ub),
        gain_pct=ratio,
        gain_lower=lo,
        gain_upper=hi,
        wins=int(np.sum(d < -EPS)),
        ties=int(np.sum(np.abs(d) <= EPS)),
        losses=int(np.sum(d > EPS)),
        median=float(np.median(d)),
        worst_parent=parents[int(d.argmax())],
        worst_delta=float(d.max()),
        best_parent=parents[int(d.argmin())],
        best_delta=float(d.min()),
        parents=len(parents),
    )


def exact(d):
    """Full randomization orbit. Include equality at both tails, allowing only FP summation error."""
    d = np.asarray(d, dtype=float)
    assert 0 < len(d) <= 20
    total = np.zeros(1)
    for v in d:
        total = np.concatenate((total + v, total - v))
    tol = 32 * np.finfo(float).eps * float(np.abs(d).sum())
    return float(np.mean(np.abs(total) >= abs(float(d.sum())) - tol))


def holm(p):
    """Adjust the six secondary p-values together by Holm's step-down procedure."""
    assert set(p) == set("abcdef") and all(0 <= v <= 1 for v in p.values())
    order = sorted(p, key=lambda a: (p[a], a))
    top = 0.0
    result = {}
    for i, k in enumerate(order):
        # The running maximum keeps adjusted p-values monotone in the sorted order.
        top = max(top, (6 - i) * p[k])
        result[k] = min(1.0, top)
    return result


def load(split):
    """Validate score coverage and index case metrics by method, reference and fit."""
    data = Reader(split)
    out = REP / split
    cover = read(out / "coverage.json")
    assert cover["lock"] == data.lock
    checked(cover["score_files"])
    cases = data.cases
    assert sorted({e["parent"] for e in cases}) == [e["parent"] for e in cases[::6]]
    assert [(e["spp"], e["repeat"]) for e in cases] == [
        (s, r) for s in (8, 32) for r in (1, 2, 3)
    ] * 20
    order = {e["case"]: i for i, e in enumerate(cases)}
    # The training axis is keyed by seed, never by quality or file order.
    d = {}
    for r in rows(out / "per-case.csv.gz"):
        k = r["group"]
        seeds = SEED_NAMES[1:] if trained(k) else ["all"]
        if k not in d:
            d[k] = np.full((len(seeds), 3, 120, len(KEEP)), np.nan)
        idx = (
            seeds.index(r["training_seed"] if trained(k) else "all"),
            REFS.index(r["reference"]),
            order[r["case"]],
        )
        assert np.isnan(d[k][idx]).all()
        d[k][idx] = [float(r[m]) if r[m] else np.nan for m in KEEP]
    assert sum(a.shape[0] for a in d.values()) == cover["methods"]
    common = np.isnan(d["raw"][0, :, :, 0])
    for a in d.values():
        assert np.isfinite(a[:, :, :, 1:]).all() and np.all(np.isnan(a[:, :, :, 0]) == common)
    return cases, d


def by_spp(arr, s):
    # arr is ordered by parent, then spp, then render seed. Preserve both axes even for zero raw q.
    """Reshape cases by scene, sample budget and repeat without dropping singleton axes."""
    v = arr.reshape(20, 2, 3, -1)
    return v if s == "both" else v[:, [0 if s == "8" else 1]]


def reduce(values, s):
    """Average repeats within budgets and sum pixel counts within each scene."""
    v = by_spp(values, s)
    assert np.isfinite(v[:, :, :, 1:]).all()
    # A zero denominator is excluded from q only. An empty spp leaves an incomplete endpoint.
    if np.any(np.isnan(v[:, :, :, 0]).all(axis=2)):
        raise ArithmeticError(
            "No defined q in one parent/spp. Primary incomplete, preserve raw absolute table."
        )
    a = np.nanmean(v, axis=2).mean(axis=1)
    # A pixel event belongs to one frame. Averaging counts like image errors would understate the
    # total number of events.
    for k in COUNTS:
        j = KEEP.index(k)
        a[:, j] = v[:, :, :, j].sum(axis=(1, 2))
    return a


def summary(a):
    """Combine scene means and verify that persistent and new flags explain the total."""
    v = {k: float(a[:, i].sum() if k in COUNTS else a[:, i].mean()) for i, k in enumerate(KEEP)}
    for sign in SIGNS:
        assert abs(v["output_" + sign] - v["persistent_" + sign] - v["new_" + sign]) < 1e-7
    return v


def vector(arr, ref, seed):
    """Select a reference and one fit or average the available fit scores."""
    raw = arr[:, REFS.index(ref)]
    if seed == "all" or len(raw) == 1:
        return raw.mean(0)
    return raw[SEED_NAMES[1:].index(seed)]


def analyze(split):
    """Evaluate the locked contrasts and export paired, regional and test results."""
    out = REP / split
    cases, x = load(split)
    selection = read(REP / "selection.json")
    pairs = contrasts(selection["winner"])
    parents = [e["parent"] for e in cases[::6]]
    families = [e["family"] for e in cases[::6]]
    methods, regions, scene, per_pair, per_family, stats = [], [], [], [], [], []
    store = {}
    for g, arr in x.items():
        for seed in SEED_NAMES if trained(g) else ["all"]:
            for ref in REFS:
                v = vector(arr, ref, seed)
                for s in SPP:
                    a = reduce(v, s)
                    store[g, seed, ref, s] = a
                    key = dict(split=split, group=g, training_seed=seed, reference=ref, spp=s)
                    z = summary(a)
                    entry = dict(
                        **key,
                        parents=20,
                        observations=120 if s == "both" else 60,
                        seed_count=3 if seed == "all" and trained(g) else 1,
                        **z,
                    )
                    methods.append(entry)
                    if seed == "all" and s == "both":
                        regions.append(entry)
                    for j, p in enumerate(parents):
                        scene.append(
                            dict(**key, parent=p, family=families[j], **dict(zip(KEEP, a[j])))
                        )
    pvalues = {}
    for label, (cand, base) in pairs.items():
        seeds = SEED_NAMES if trained(cand) or trained(base) else ["all"]
        for seed in seeds:
            for ref in REFS:
                a, b = [vector(x[g], ref, seed) for g in (cand, base)]
                key = dict(
                    split=split,
                    contrast=label,
                    training_seed=seed,
                    reference=ref,
                    candidate=cand,
                    baseline=base,
                )
                for j, e in enumerate(cases):
                    per_pair.append(
                        dict(
                            **key,
                            case=e["case"],
                            parent=e["parent"],
                            family=e["family"],
                            spp=e["spp"],
                            repeat=e["repeat"],
                            candidate_q=a[j, 0],
                            baseline_q=b[j, 0],
                            candidate_rgb_rmse=a[j, 1],
                            baseline_rgb_rmse=b[j, 1],
                            **{
                                "delta_" + k: float(z) if np.isfinite(z) else None
                                for k, z in zip(KEEP, a[j] - b[j])
                            },
                        )
                    )
                for s in SPP:
                    left, right = [
                        store[g, seed if trained(g) else "all", ref, s] for g in (cand, base)
                    ]
                    for idx, metric in enumerate(SCORES):
                        c, d = left[:, idx], right[:, idx]
                        r = effect(c, d, parents)
                        stats.append(dict(**key, spp=s, metric=metric, **r))
                        if (
                            label in ENDPOINTS
                            and seed == "all"
                            and ref == "mean"
                            and s == "both"
                            and metric == "q"
                        ):
                            pvalues[label] = exact(c - d)
                    for family in sorted(set(families)):
                        jj = [j for j, f in enumerate(families) if f == family]
                        assert len(jj) == 2
                        per_family.append(
                            dict(
                                **key,
                                spp=s,
                                family=family,
                                parents=2,
                                candidate_q=left[jj, 0].mean(),
                                baseline_q=right[jj, 0].mean(),
                                candidate_rgb_rmse=left[jj, 1].mean(),
                                baseline_rgb_rmse=right[jj, 1].mean(),
                                **{
                                    "delta_" + k: v
                                    for k, v in summary(left[jj] - right[jj]).items()
                                },
                            )
                        )
    assert len(per_pair) == len(pairs) * 360 + sum(
        1080 for a, b in pairs.values() if trained(a) or trained(b)
    )
    assert set(pvalues) == set(ENDPOINTS)
    family = {k: pvalues.get(k, 1.0) for k in "abcdef"}
    adj = holm(family)
    tests = []
    for k in ("primary", *"abcdef"):
        tests.append(
            dict(
                contrast=k,
                status="deferred" if k == "e" else "complete",
                p_exact=pvalues.get(k),
                p_for_holm=family.get(k),
                p_holm=adj[k] if k not in ("primary", "e") else None,
                orbit=2**20 if k != "e" else None,
            )
        )
    reference = []
    index = {
        (r["contrast"], r["training_seed"], r["reference"], r["spp"], r["metric"]): r for r in stats
    }
    means = {(r["group"], r["training_seed"], r["reference"], r["spp"]): r for r in methods}
    for label, (cand, base) in pairs.items():
        for seed in SEED_NAMES if trained(cand) or trained(base) else ["all"]:
            for s in SPP:
                for metric in KEEP:
                    delta = {}
                    for ref in REFS:
                        va, vb = [
                            means[g, seed if trained(g) else "all", ref, s][metric]
                            for g in (cand, base)
                        ]
                        delta[ref] = va - vb
                        if metric in SCORES:
                            assert (
                                abs(index[label, seed, ref, s, metric]["delta"] - delta[ref])
                                < 1e-12
                            )
                    reference.append(
                        dict(
                            contrast=label,
                            training_seed=seed,
                            spp=s,
                            metric=metric,
                            **delta,
                            sign_flip=min(delta.values()) < -1e-12 and max(delta.values()) > 1e-12,
                        )
                    )
    targets = {
        "summary.csv": methods,
        "regional.csv": regions,
        "effects.csv": stats,
        "parent.csv.gz": scene,
        "paired.csv.gz": per_pair,
        "family.csv.gz": per_family,
        "tests.csv": tests,
        "reference-sensitivity.csv.gz": reference,
    }
    for name, values in targets.items():
        table(out / name, values)
    result = dict(
        contrasts=pairs,
        training_seeds=SEEDS,
        stats=C["bootstrap"],
        p=pvalues,
        holm=adj,
        slots=6,
        deferred=["e"],
        resampling="PCG64 paired parents, identical index draws. Gains recomputed for each resample.",
        rows={k: len(v) for k, v in targets.items()},
        hashes=hashes([out / k for k in targets]),
    )
    write(out / "analysis.json", result)
    print(split, result["rows"], state(), flush=True)


if __name__ == "__main__":
    analyze(sys.argv[1])
