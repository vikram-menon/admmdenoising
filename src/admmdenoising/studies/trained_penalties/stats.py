"""Balanced, paired E11 estimands. Each raw or guided image has only one score per reference."""

import sys
import time
from collections import Counter

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test.data import (
    checked,
    hashes,
    now,
    read,
    rows,
    sha256,
    table,
    write,
)

from .sources import DEV, REFS, SEEDS, TEST, C, load, path

ARMS = tuple(C["expected_images"])
FITS = tuple(a for a in ARMS if C["expected_images"][a] == 360)
CONTRASTS = tuple(C["contrasts"])
SPP = ("both", "8", "32")
SIGNS = ("pos", "neg")
ERRORS = (
    "q",
    "rgb_rmse",
    "raw_rgb_rmse",
    "luminance_rmse",
    "luminance_bias",
    "dim_rmse",
    "dim_mae",
    "dim_bias",
    "highlight_rmse",
    "highlight_mae",
    "highlight_bias",
    "psnr_db",
    "ssim",
)
COUNTS = (
    "pixels",
    "dim_n",
    "highlight_n",
    "eligible_highlights",
    "lost_highlights",
    *(
        name + "_" + sign
        for sign in SIGNS
        for name in ("raw", "eligible_new", "persistent", "new", "output", "excess", "new_excess")
    ),
)
FIELDS = ERRORS + COUNTS
I = {f: i for i, f in enumerate(FIELDS)}
TESTED = tuple(
    f
    for f in FIELDS
    if f
    not in (
        "raw_rgb_rmse",
        "pixels",
        "dim_n",
        "highlight_n",
        "eligible_highlights",
        "raw_pos",
        "raw_neg",
        "eligible_new_pos",
        "eligible_new_neg",
    )
)
BASIC = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_mae",
    "new_pos",
    "new_neg",
    "output_pos",
    "output_neg",
    "excess_pos",
    "excess_neg",
    "lost_highlights",
)


def gain(a, b):
    """Return percentage error reduction for a nonzero baseline."""
    return float(100 * (1 - a / b)) if b else None


def sign(d):
    """Apply the study's tie tolerance to a signed difference."""
    return int(d > C["tie"]) - int(d < -C["tie"])


def outcome(d):
    """Translate candidate-minus-baseline error into a win, tie or loss."""
    return {-1: "win", 0: "tie", 1: "loss"}[sign(d)]


def joint(ds, do):
    """Classify simultaneous improvements over scalar and direct denoising."""
    if not sign(ds) or not sign(do):
        return "tie"
    return {
        (True, True): "both",
        (True, False): "S only",
        (False, True): "O only",
        (False, False): "neither",
    }[ds < 0, do < 0]


def read_matrix(out, entries):
    """Axes are reference, fit, sorted case and metric. The case order fixes parent/spp/repeat."""
    by = {e["case"]: i for i, e in enumerate(entries)}
    assert len(by) == 120 and list(by) == sorted(by)
    assert list(by) == [
        f"{p}/{s:02d}spp-r{r}"
        for p in sorted({e["parent"] for e in entries})
        for s in (8, 32)
        for r in (1, 2, 3)
    ]
    values = {a: np.full((3, 3 if a in FITS else 1, 120, len(FIELDS)), np.nan) for a in ARMS}
    keys = set()
    for r in rows(out / "per-case.csv.gz"):
        a = r["arm"]
        s = SEEDS.index(int(r["training_seed"])) if a in FITS else 0
        j, i = REFS.index(r["reference"]), by[r["case"]]
        assert r["split"] == TEST and r["status"] == "ok" and (a in FITS or not r["training_seed"])
        assert (a, j, s, i) not in keys
        keys.add((a, j, s, i))
        values[a][j, s, i] = [float(r[f]) if r[f] else np.nan for f in FIELDS]
    assert len(keys) == 6480 and all(np.isfinite(a[:, :, :, 1:]).all() for a in values.values())
    if any(np.isnan(a[:, :, :, 0]).any() for a in values.values()):
        raise ValueError(
            "Incomplete q support. Absolute scores and zero_denominator flags retained in per-case.csv.gz."
        )
    for a in values.values():
        for f in (
            "raw_rgb_rmse",
            "dim_n",
            "highlight_n",
            "raw_pos",
            "raw_neg",
            "eligible_highlights",
        ):
            assert np.all(a[:, :, :, I[f]] == values["Raw"][:, :, :, I[f]])
    return values


def indices(spp, n=20):
    """Select complete repeat blocks at the requested sampling budget."""
    x = np.arange(n * 6).reshape(n, 2, 3)
    return (x if spp == "both" else x[:, ("8", "32").index(spp)]).reshape(n, -1)


def reduce_cases(x, idx):
    """Reduce selected frames to one row per parent scene.

    Each row of idx selects the same set of sample budgets and repeats for one scene. The
    caller has already chosen a fit or averaged over fits. Average the errors across frames
    and sum the counts so every rendered pixel contributes once.
    """
    selected = x[idx]
    out = selected.mean(axis=1)
    out[:, len(ERRORS) :] = selected[:, :, len(ERRORS) :].sum(axis=1)
    return out


def combine(parents):
    """Average scene errors while pooling their event counts."""
    x = parents.mean(axis=0)
    x[len(ERRORS) :] = parents[:, len(ERRORS) :].sum(axis=0)
    return x


def metrics(x):
    """Report per-megapixel counts and rates over eligible pixels."""
    r = dict(zip(FIELDS, x, strict=True))
    for f in COUNTS[1:]:
        r[f + "_per_mp"] = r[f] * 1e6 / r["pixels"]
    for a, b in [
        ("lost_highlights", "eligible_highlights"),
        *(
            (k + "_" + s, t + "_" + s)
            for s in SIGNS
            for k, t in (("new", "eligible_new"), ("persistent", "raw"))
        ),
    ]:
        r[a + "_rate"] = r[a] / r[b] if r[b] else None
    return r


def draw_counts(n):
    """Count how often each scene appears in every bootstrap draw."""
    b = C["bootstrap"]
    indices = np.random.Generator(np.random.PCG64(b["seed"])).integers(n, size=(b["draws"], n))
    return (indices[..., None] == np.arange(n)).sum(axis=1).astype(float)


def resample(parents, counts):
    """Rebuild means and totals using the same resampled scenes."""
    draws = counts @ parents
    # Multiplicities already produce totals. Only the error
    # columns need division by the number of sampled scenes.
    draws[:, : len(ERRORS)] /= len(parents)
    return draws


def bounds(sample):
    """Extract the configured percentile bounds along the draw axis."""
    return tuple(np.percentile(sample, C["bootstrap"]["percentiles"], axis=0))


def spread(arm, other, b1, b0, scene_ids, case_ids, case_effect):
    """Summarize between-scene variation and extreme paired changes."""
    a, b = combine(arm), combine(other)
    lower, upper = bounds(b1 - b0)
    for f in TESTED:
        j = I[f]
        d = arm[:, j] - other[:, j]
        if f in ("psnr_db", "ssim"):
            d = -d
        elif f.endswith("bias"):
            d = abs(arm[:, j]) - abs(other[:, j])
        v = dict(
            metric=f,
            candidate=a[j],
            baseline=b[j],
            delta=a[j] - b[j],
            lo=lower[j],
            hi=upper[j],
            wins=int((d < -C["tie"]).sum()),
            ties=int((abs(d) <= C["tie"]).sum()),
            losses=int((d > C["tie"]).sum()),
            worst_parent=scene_ids[d.argmax()],
            worst_delta=arm[d.argmax(), j] - other[d.argmax(), j],
        )
        if f in ("q", "rgb_rmse"):
            valid = b0[:, j] != 0
            g = 100 * (1 - b1[valid, j] / b0[valid, j])
            lo, hi = bounds(g) if valid.any() else (None, None)
            v.update(
                gain_pct=gain(a[j], b[j]),
                gain_lo=lo,
                gain_hi=hi,
                undefined_draws=int((~valid).sum()),
                worst_case=case_ids[case_effect[:, j].argmax()],
                worst_case_delta=case_effect[:, j].max(),
            )
        yield v


def match(a, b):
    """Compute paired metric differences and normalized and absolute gains."""
    r = {f + "_delta": a[I[f]] - b[I[f]] for f in TESTED}
    for f in ("q", "rgb_rmse"):
        r[f + "_candidate"], r[f + "_baseline"] = a[I[f]], b[I[f]]
    r.update(
        q_outcome=outcome(r["q_delta"]),
        q_better_dim_worse=sign(r["q_delta"]) < 0 and r["dim_rmse_delta"] > 0,
        q_better_new_pos_worse=sign(r["q_delta"]) < 0 and r["new_pos_delta"] > 0,
    )
    return r


def pair_rows(values, entries):
    """Emit matched observations for each registered method contrast."""
    for contrast in CONTRASTS:
        a, b = contrast.split("-")
        for j, ref in enumerate(REFS):
            x, y = values[a][j], values[b][j]
            variants = [("case", "all", x.mean(axis=0), y.mean(axis=0))]
            if b in FITS:
                variants.extend(("fit", s, x[i], y[i]) for i, s in enumerate(SEEDS))
            for level, s, u, v in variants:
                for e, p, q in zip(entries, u, v, strict=True):
                    yield dict(
                        split=TEST,
                        contrast=contrast,
                        candidate_arm=a,
                        baseline_arm=b,
                        level=level,
                        reference=ref,
                        training_seed=s,
                        **{
                            k: e[k]
                            for k in (
                                "case",
                                "family",
                                "parent",
                                "spp",
                                "repeat",
                                "first_seed",
                                "last_seed",
                            )
                        },
                        **match(p, q),
                    )


def sensitivity(values):
    """Measure the effects of varying reference and training seed inclusion."""
    variants = [("all", "all", [0, 1, 2])]
    for i, s in enumerate(SEEDS):
        variants.extend([("single", s, [i]), ("omit", s, [k for k in range(3) if k != i])])
    for j, ref in enumerate(REFS):
        for spp in SPP:
            idx = indices(spp)
            for typ, seed, keep in variants:
                p = {
                    a: reduce_cases(v[j, keep].mean(axis=0), idx)
                    for a, v in values.items()
                    if a in FITS
                }
                for contrast in CONTRASTS:
                    a, b = contrast.split("-")
                    if b not in FITS:
                        continue
                    u, v = combine(p[a]), combine(p[b])
                    delta = p[a][:, 0] - p[b][:, 0]
                    yield dict(
                        split=TEST,
                        contrast=contrast,
                        reference=ref,
                        spp=spp,
                        mode=typ,
                        seed=seed,
                        retained=" ".join(str(SEEDS[i]) for i in keep),
                        parents=20,
                        observations=idx.size,
                        gain_pct=gain(u[0], v[0]),
                        e_gain_pct=gain(u[1], v[1]),
                        wins=int((delta < -C["tie"]).sum()),
                        ties=int((abs(delta) <= C["tie"]).sum()),
                        losses=int((delta > C["tie"]).sum()),
                        **match(u, v),
                    )


def development(summary):
    """Align the trained test results with their earlier development summaries."""
    names = {"S": "MS/S@0.5", "O": "MS/O", "P": "MS/P@0.5", "F": "MS/F@0.5", "F1": "MS/F@1"}
    dev = {
        (r["method"], r["reference"], r["spp"]): r
        for r in rows(DEV / "analysis/method-means.csv.gz")
        if r["method"] in names.values() and r["training_seed"] == "mean"
    }
    test = {(r["arm"], r["reference"], r["spp"]): r for r in summary if r["training_seed"] == "all"}
    assert len(dev) == 45
    assert [round(float(dev[names[a], "mean", "both"]["q"]), 5) for a in "OSFP"] == [
        0.51111,
        0.40552,
        0.39547,
        0.38895,
    ]
    for contrast in CONTRASTS:
        a, b = contrast.split("-")
        if b not in names:
            continue
        for ref in REFS:
            for spp in SPP:
                u, v = dev[names[a], ref, spp], dev[names[b], ref, spp]
                x, y = test[a, ref, spp], test[b, ref, spp]
                for f in TESTED:
                    if f not in u:
                        continue
                    r = dict(
                        contrast=contrast,
                        reference=ref,
                        spp=spp,
                        metric=f,
                        dev_parents=10,
                        exposed_parents=20,
                        unit="per image" if f in COUNTS else "mean",
                        dev_method=names[a],
                        dev_control=names[b],
                    )
                    for label, i, j, n in (("dev", u, v, 10), ("exposed", x, y, 20)):
                        count = n * (6 if spp == "both" else 3)
                        divisor = count if f in COUNTS else 1
                        lhs, rhs = float(i[f]) / divisor, float(j[f]) / divisor
                        r.update(
                            {
                                label + "_observations": count,
                                label + "_candidate": lhs,
                                label + "_baseline": rhs,
                                label + "_delta": lhs - rhs,
                                label + "_gain_pct": (
                                    gain(lhs, rhs)
                                    if f not in ("ssim", "psnr_db") and not f.endswith("bias")
                                    else None
                                ),
                            }
                        )
                    yield r


def analyze(values, entries):
    """Reduce matched observations by scene and generate the study comparisons."""
    parents = [e["parent"] for e in entries[::6]]
    families = [e["family"] for e in entries[::6]]
    assert parents == sorted(set(parents)) and list(Counter(families).values()) == [2] * 10
    counts = draw_counts(len(parents))
    summary, effects, regional, scenes, scores, groups, joints = [], [], [], [], [], [], []
    reference = {}
    for j, ref in enumerate(REFS):
        frame = {a: x[j].mean(axis=0) for a, x in values.items()}
        for spp in SPP:
            idx = indices(spp)
            case_ids = [entries[i]["case"] for i in idx.ravel()]
            meta = dict(split=TEST, reference=ref, spp=spp)
            data = {a: reduce_cases(z, idx) for a, z in frame.items()}
            draws = {a: resample(z, counts) for a, z in data.items()}
            for a, z in data.items():
                variants = [("all", z)]
                if a in FITS:
                    variants.extend(
                        (s, reduce_cases(values[a][j, i], idx)) for i, s in enumerate(SEEDS)
                    )
                for s, p in variants:
                    summary.append(
                        dict(
                            **meta,
                            arm=a,
                            training_seed=s,
                            parents=20,
                            observations=idx.size,
                            fits=3 if s == "all" and a in FITS else 1,
                            **metrics(combine(p)),
                        )
                    )
                for parent, family, p in zip(parents, families, z, strict=True):
                    scores.append(dict(**meta, parent=parent, family=family, arm=a, **metrics(p)))
            for contrast in CONTRASTS:
                a, b = contrast.split("-")
                base = dict(**meta, contrast=contrast, candidate_arm=a, baseline_arm=b)
                p, q = data[a], data[b]
                x, y = combine(p), combine(q)
                obs = (frame[a] - frame[b])[idx.ravel()]
                for result in spread(p, q, draws[a], draws[b], parents, case_ids, obs):
                    effects.append(
                        dict(
                            **base,
                            parents=20,
                            observations=idx.size,
                            fit_pairs=idx.size * 3 if b in FITS else 0,
                            **result,
                        )
                    )
                region = dict(**base, parents=20, observations=idx.size)
                lhs, rhs = metrics(x), metrics(y)
                for f in lhs:
                    region[f + "_candidate"], region[f + "_baseline"] = lhs[f], rhs[f]
                    region[f + "_delta"] = lhs[f] - rhs[f] if None not in (lhs[f], rhs[f]) else None
                regional.append(region)
                for parent, family, u, v in zip(parents, families, p, q, strict=True):
                    scenes.append(
                        dict(
                            **base,
                            parent=parent,
                            family=family,
                            observations=idx.shape[1],
                            **match(u, v),
                        )
                    )
                for fam in sorted(set(families)):
                    mask = np.array(families) == fam
                    u, v = combine(p[mask]), combine(q[mask])
                    groups.append(
                        dict(
                            **base,
                            family=fam,
                            parents=2,
                            observations=idx.shape[1] * 2,
                            gain_pct=gain(u[0], v[0]),
                            **match(u, v),
                        )
                    )
                for f in TESTED:
                    entry = reference.setdefault((contrast, spp, f), {})
                    entry[ref] = (x[I[f]] - y[I[f]], (p - q)[:, I[f]], obs[:, I[f]])
            for i, parent in enumerate(parents):
                o, s, p = (data[k][i, 0] for k in "OSP")
                assert abs((s - o) + (p - s) - (p - o)) < 1e-12
                joints.append(
                    dict(
                        **meta,
                        parent=parent,
                        family=families[i],
                        O=o,
                        S=s,
                        P=p,
                        S_minus_O=s - o,
                        P_minus_S=p - s,
                        P_minus_O=p - o,
                        category=joint(p - s, p - o),
                    )
                )
    sensitivity_refs = []
    for (contrast, spp, f), r in reference.items():
        m, a, b = r["mean"][0], r["A"][0], r["B"][0]
        row = dict(
            split=TEST,
            contrast=contrast,
            spp=spp,
            metric=f,
            mean_delta=m,
            A_delta=a,
            B_delta=b,
            A_vs_B=sign(a) != sign(b),
            A_vs_mean=sign(a) != sign(m),
            B_vs_mean=sign(b) != sign(m),
        )
        for x, y in (("A", "B"), ("A", "mean"), ("B", "mean")):
            flips = [
                p for p, i, j in zip(parents, r[x][1], r[y][1], strict=True) if sign(i) != sign(j)
            ]
            row[x + "_" + y + "_parents"] = len(flips)
            row[x + "_" + y + "_parent_ids"] = " ".join(flips)
            row[x + "_" + y + "_cases"] = sum(
                sign(i) != sign(j) for i, j in zip(r[x][2], r[y][2], strict=True)
            )
        sensitivity_refs.append(row)
    pairs = list(pair_rows(values, entries))
    return {
        "summary.csv": summary,
        "effects.csv": effects,
        "by-parent.csv.gz": scenes,
        "parent-scores.csv.gz": scores,
        "by-family.csv": groups,
        "joint-parents.csv": joints,
        "regional.csv": regional,
        "paired.csv.gz": pairs,
        "tradeoffs.csv": [
            r
            for r in pairs
            if r["level"] == "case"
            and r["reference"] == "mean"
            and (r["q_better_dim_worse"] or r["q_better_new_pos_worse"])
        ],
        "seed-sensitivity.csv": list(sensitivity(values)),
        "reference-sensitivity.csv": sensitivity_refs,
        "development-vs-exposed.csv": list(development(summary)),
    }


def main(run):
    """Write analysis tables after verifying the input manifest."""
    h, v = load(run)
    out = path(run)
    checked(read(out / "archive-checks.json")["result"]["hashes"])
    start = time.perf_counter()
    tables = analyze(read_matrix(out, v["cases"]), v["cases"])
    for name, data in tables.items():
        table(out / name, data)
        print(name, len(data), flush=True)
    write(
        out / "analysis.json",
        dict(
            lock=h,
            command=sys.orig_argv,
            utc=now(),
            wall_s=time.perf_counter() - start,
            counts={k: len(v) for k, v in tables.items()},
            hashes=hashes([out / k for k in tables]),
            source=sha256(source_file("e11_stats.py")),
        ),
        replace=True,
    )


if __name__ == "__main__":
    from .run import failure

    try:
        main(sys.argv[1])
    except BaseException:
        failure(sys.argv[1])
        raise
