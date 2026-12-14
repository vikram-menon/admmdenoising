"""Offline integrity and independent paired analysis checks from the exported flat scores."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.paths import test_file

from .data import (
    ART,
    CFG,
    REPORT,
    RUN,
    WEIGHTS,
    check,
    digest,
    entries,
    immutable,
    read_json,
    read_rows,
    resources,
    sha256,
    stage,
    verify,
)
from .stats import FIELDS, METHODS, METRICS, SEEDS, TOTALS, comparisons


def near(x, y, why="numeric discrepancy"):
    """Reject a replayed score outside the floating-point tolerance."""
    if not np.isclose(float(x), float(y), atol=2e-12, rtol=2e-12):
        raise ValueError((why, x, y))


def rows(name):
    """Stream a named table from the training report."""
    return read_rows(REPORT / name)


def exported():
    """Check analysis digests and the plans behind each stage."""
    info = read_json(REPORT / "analysis.json")
    for k, v in info["records"].items():
        verify(REPORT / k, v["sha256"])
        check(sum(1 for r in rows(k)) == v["rows"], k)
    verify(REPORT / "analysis-plan.json", info["plan"])
    for p in REPORT.glob("*-plan.json"):
        detail = read_json(p)
        verify(RUN, detail["policy"]["run"])
        for f, h in detail["policy"]["code"].items():
            old = p.name == "export-scores-plan.json" and f == "src/admmdenoising/e09_collect.py"
            verify(REPORT / "e09_collect.py.txt" if old else Path(f), h)
    for f, h in read_json(REPORT / "analysis-plan.json")["policy"]["inputs"].items():
        verify(REPORT / f, h)
    training = read_json(REPORT / "training-verification.json")
    verify(REPORT / "model-registry.json", training["registry"])
    registry = read_json(REPORT / "model-registry.json")
    verify(REPORT / "checkpoint-index.json", registry["checkpoint_index"])
    for m in registry["models"]:
        verify(Path(m["checkpoint"]), m["checkpoint_sha256"])
    check(
        len(list(rows("batches.csv.gz"))) == 12000 and len(list(rows("losses.csv.gz"))) == 12000,
        "Training logs",
    )
    trace = list(rows("traces.csv.gz"))
    check(len(trace) == 12240 and len(list(rows("scalar-identity.csv"))) == 2160, "Traces")
    check(
        sum(r["key"].endswith("-single") for r in trace) == 720
        and all(
            all(
                (r[k] == "") == r["key"].endswith("-single")
                for k in ("primal_rms", "dual_rms", "x_change_rms", "z_change_rms", "u_change_rms")
            )
            for r in trace
        ),
        "Trace fields",
    )
    for s in rows("scalar-identity.csv"):
        check(all(float(s[k]) <= v for k, v in CFG["scalar_tolerance"].items()), s)
    check(read_json(REPORT / "tests.json")["passed"] == 85, "Test count")
    for n, h in read_json(REPORT / "tests.json")["sha256"].items():
        verify(test_file(n + ".py"), h)
    return info


def audit_inputs():
    """Validate training and development source files and their saved arrays."""
    from .data import CORPUS, ROOT

    records = entries("train-v2") + entries("dev-v2")
    checked = set()
    for e in records:
        d = ROOT / e["split"] / e["parent"]
        for filename, key in [
            ("manifest.json", "manifest"),
            ("reference-1.npz", "ref_a"),
            ("reference-2.npz", "ref_b"),
            (f"input-{e['spp']:02d}spp-r{e['repeat']}.npz", "input"),
        ]:
            f = d / filename
            if f not in checked:
                verify(f, e[key + "_sha256"])
                checked.add(f)
    check(len(checked) == 450, "Data hash count")
    verify(CORPUS / "corpus.json", sha256(REPORT / "corpus.json"))
    corpus = read_json(REPORT / "corpus.json")
    arrays = list(corpus["targets"].values()) + [
        f for r in corpus["inputs"] for f in r["arrays"].values()
    ]
    for obj in arrays:
        verify(CORPUS / obj["file"], obj["sha256"])
    check(len(arrays) == 1000, "Variant files")
    return len(checked), len(arrays)


def verify_long():
    """Reconcile detailed artifact measurements with the per-case score ledger."""
    scores = {}
    hashes = {}
    n = 0
    for f in ("artifact-metrics.csv.gz", "frozen-artifact-metrics.csv.gz"):
        for r in rows(f):
            k = (r["case"], r["reference"], r["method"], r["training_seed"])
            check(k not in scores and r["split"] == "dev-v2" and r["status"] == "ok", k)
            check(
                sum(
                    int(r[a + "_to_" + b])
                    for a in ("neg", "ok", "pos")
                    for b in ("neg", "ok", "pos")
                )
                == 65536,
                k,
            )
            check(
                int(r["eligible_highlights"]) >= int(r["lost_highlights"])
                and 0 <= float(r["ssim"]) <= 1.0000001
                and r["zero_denominator"] == "False",
                k,
            )
            for s in ("pos", "neg"):
                check(
                    int(r["raw_" + s])
                    == sum(
                        int(r[x + "_" + s]) for x in ("corrected", "persistent", "overcorrected")
                    ),
                    k,
                )
            scores[k] = {a: float(r[a]) for a in FIELDS}
            path = Path(r["prediction"])
            if path not in hashes:
                hashes[path] = verify(path, r["archive_sha256"])
            check(hashes[path] == r["archive_sha256"], k)
            n += 1
    check(len(hashes) == 420 and len(scores) == 7020, n)
    seen = set()
    for r in rows("per-case.csv.gz"):
        k = (r["case"], r["reference"], r["method"], r["training_seed"])
        check(k not in seen and all(float(r[a]) == v for a, v in scores[k].items() if a in r), k)
        seen.add(k)
    check(seen == scores.keys(), "Flat score inventory")
    pairs = set()
    for r in rows("paired.csv.gz"):
        s = r["training_seed"]
        a, b = r["candidate"], r["baseline"]
        k = r["case"], r["reference"], r["contrast"], s
        check(k not in pairs and r["contrast"] == a + " vs " + b, k)
        left, right = (scores[k[0], k[1], m, "" if m.startswith("frozen/") else s] for m in (a, b))
        check(all(left[m] - right[m] == float(r["delta_" + m]) for m in METRICS), k)
        pairs.add(k)
    check(len(pairs) == 19980, "Paired keys")
    inter = set()
    for r in rows("interaction-cases.csv.gz"):
        k = r["case"], r["reference"], r["conditioning"], r["training_seed"]
        check(k not in inter, k)
        inter.add(k)
        for m in ("q", "rgb_rmse"):
            z = [
                scores[k[0], k[1], d + "-" + k[2] + "/" + mode, k[3]][m]
                for d in ("raw-only", "mixed")
                for mode in ("single", "firefly")
            ]
            near(float(r[m]), z[2] - z[3] - z[0] + z[1], k)
    check(len(inter) == 1080, "Interaction keys")
    return scores


def verify_effects(scores):
    # Independent indexing. Use choice and direct gather of sampled parent scores.
    """Reconstruct the paired quality and regional effects from exported scores."""
    dev = entries("dev-v2")
    by_parent = defaultdict(list)
    for e in dev:
        by_parent[e["parent"]].append(e)
    picks = np.random.default_rng(74009).choice(10, (10000, 10), replace=True)
    columns = {
        (r["method"], r["reference"], r["spp"], r["training_seed"]): r for r in rows("summary.csv")
    }
    vals = {}
    for (m, ref, spp, seed), r in columns.items():
        sids = [str(s) for s in SEEDS] if seed == "mean" else [seed if seed != "frozen" else ""]
        cases = [
            ev
            for p in sorted(by_parent)
            for ev in by_parent[p]
            if spp == "both" or str(ev["spp"]) == spp
        ]
        z = np.array(
            [[[scores[e["case"], ref, m, s][f] for f in FIELDS] for s in sids] for e in cases]
        )
        z = z.mean(1)
        vals[m, ref, spp, seed] = z.reshape(10, -1, len(FIELDS)).mean(1)
        for j, f in enumerate(FIELDS):
            near(r[f], z[:, j].sum() if f in TOTALS else z[:, j].mean(), (m, f))
    check(len(vals) == 459, "Summary keys")
    found = {}
    aggregate = 0
    for r in rows("effects.csv"):
        title, ref, n, seed = [r[k] for k in ("contrast", "reference", "spp", "training_seed")]
        a, b = [
            vals[r[k], ref, n, "frozen" if r[k].startswith("frozen/") else seed]
            for k in ("candidate", "baseline")
        ]
        check((title, ref, n, seed) not in found, title)
        found[title, ref, n, seed] = r
        if seed in ("mean", "frozen"):
            aggregate += 1
        for j, m in enumerate(("q", "rgb_rmse")):
            lhs, rhs = a[:, j], b[:, j]
            d = lhs - rhs
            for k, v in (
                ("candidate", lhs.mean()),
                ("baseline", rhs.mean()),
                ("delta", d.mean()),
                ("wins", (d < -1e-7).sum()),
                ("ties", (np.abs(d) <= 1e-7).sum()),
                ("losses", (d > 1e-7).sum()),
                ("gain_pct", 100 * (1 - lhs.mean() / rhs.mean())),
                ("worst_delta", d.max()),
            ):
                near(r[m + "_" + k], v, (title, m, k))
            if seed in ("mean", "frozen"):
                bp, bq = lhs[picks].mean(1), rhs[picks].mean(1)
                for prefix, z in (("", bp - bq), ("gain_", 100 * (1 - bp / bq))):
                    for tail, num in zip(("lo", "hi"), np.quantile(z, [0.025, 0.975]), strict=True):
                        near(r[m + "_" + prefix + tail], num, (title, m, prefix))
    check(len(found) == 1323 and aggregate == 351, "Effect keys")
    check(
        [r for r in found.values() if r["kind"] == "pipeline"]
        == list(rows("frozen-comparisons.csv")),
        "Frozen rows",
    )
    for r in rows("artifact-effects.csv"):
        m = r["metric"]
        seed = "frozen" if r["kind"] == "frozen control" else "mean"
        key = (r["contrast"], r["reference"], r["spp"], seed)
        g = found[key]
        left, right = [
            vals[g[k], key[1], key[2], "frozen" if g[k].startswith("frozen/") else seed][
                :, FIELDS.index(m)
            ]
            for k in ("candidate", "baseline")
        ]
        n = int(g["observations"]) if m in TOTALS else 1
        near(r["delta"], np.mean(left - right) * n)
        if key[1] == "mean" and key[2] == "both":
            q = np.quantile((left - right)[picks].mean(1) * n, [0.025, 0.975])
            near(r["lo"], q[0], key)
            near(r["hi"], q[1], key)
    interactions = {}
    for r in rows("training-interactions.csv"):
        c, ref, n, s = [r[k] for k in ("conditioning", "reference", "spp", "training_seed")]
        v = [
            vals[d + "-" + c + "/" + m, ref, n, s][:, :2]
            for d in ("raw-only", "mixed")
            for m in ("single", "firefly")
        ]
        interactions[c, ref, n, s] = r
        direct, loop, md, ml = v
        extra = (md - direct) - (ml - loop)
        for j, k in enumerate(("q", "rgb_rmse")):
            near(r[k + "_extra_benefit"], extra[:, j].mean())
            if s == "mean":
                for k2, z in zip(
                    ("lo", "hi"),
                    np.quantile(extra[:, j][picks].mean(1), [0.025, 0.975]),
                    strict=True,
                ):
                    near(r[k + "_" + k2], z)
        a, b, x, y = [z[:, 0] for z in v]
        near(r["G_mixed_minus_raw_pp"], 100 * (b.mean() / a.mean() - y.mean() / x.mean()))
        if s == "mean":
            # Reuse the same scene indices for both training groups and take the difference of
            # gains inside each draw.
            pp = 100 * (b[picks].sum(1) / a[picks].sum(1) - y[picks].sum(1) / x[picks].sum(1))
            lo, hi = np.quantile(pp, [0.025, 0.975])
            near(r["pp_lo"], lo)
            near(r["pp_hi"], hi)
    check(len(interactions) == 72, "Interaction groups")
    consistency = 0
    for r in rows("seed-consistency.csv"):
        title, ref, n, k = [r[v] for v in ("contrast", "reference", "spp", "effect")]
        x = np.array([float(r["seed_" + str(s)]) for s in SEEDS])
        for i, s in enumerate(SEEDS):
            if r["kind"] == "interaction":
                y = interactions[title.split("/")[-1], ref, n, str(s)][k]
            elif k.startswith("delta_"):
                m = k[6:]
                a, b = title.split(" vs ")
                y = float(columns[a, ref, n, str(s)][m]) - float(
                    columns[b, ref, n, "frozen" if b.startswith("frozen/") else str(s)][m]
                )
            else:
                y = found[title, ref, n, str(s)][k]
            near(x[i], y, (title, k, s))
        near(r["mean"], x.mean())
        near(r["sample_sd"], np.sqrt(np.sum((x - x.mean()) ** 2) / 2))
        near(r["tied"], np.sum(abs(x) <= 1e-7))
        if r["benefit"] != "signed only":
            v = x if r["benefit"] == "positive" else -x
            near(r["improved"], (v > 1e-7).sum())
            near(r["worse"], (v < -1e-7).sum())
        consistency += 1
    reversal = []
    for r in rows("reference-sensitivity.csv.gz"):
        z = [float(r[q]) for q in ("mean", "A", "B")]
        check((min(z) < -1e-7 and max(z) > 1e-7) == (r["sign_reversal"] == "True"), r)
        if (
            r["sign_reversal"] == "True"
            and r["spp"] == "both"
            and r["training_seed"] in ("mean", "frozen")
        ):
            reversal.append([r["contrast"], r["metric"]])
    return dict(
        summaries=len(columns),
        effects=len(found),
        aggregate_groups=aggregate,
        resampled_intervals=aggregate * 4,
        interactions=len(interactions),
        seed_consistency=consistency,
        pooled_reversals=reversal,
    )


def main():
    """Record independent coverage and numerical checks for the completed analysis."""
    info = exported()
    checked, arrays = audit_inputs()
    scores = verify_long()
    res = verify_effects(scores)
    data = dict(
        analysis=sha256(REPORT / "analysis.json"),
        verification_code=sha256(Path(__file__)),
        files_rehashed=checked,
        corpus_arrays=arrays,
        scores=len(scores),
        paired=19980,
        paired_interactions=1080,
        coverage=read_json(REPORT / "coverage.json"),
        **res,
    )
    immutable(REPORT / "verification.json", data)
    print(
        "Verified",
        len(scores),
        "scores",
        res["resampled_intervals"],
        "q, RGB and gain intervals",
        resources(),
    )


if __name__ == "__main__":
    main()
