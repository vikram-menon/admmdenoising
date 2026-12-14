"""Reopen artifacts and independently rebuild estimates from per-case image evidence."""

import json
import math
import sys
import time
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from .data import (
    ART,
    AUDIT,
    REFS,
    REP,
    SEEDS,
    TEST,
    C,
    Reader,
    check,
    checked,
    digest,
    hashes,
    now,
    read,
    rows,
    sha256,
    state,
    write,
)
from .infer import REG, SOURCES, STAGES, methods, stage_of
from .score import ALL, COUNTS, REGIONS, SIGNS
from .stats import ENDPOINTS, KEEP, SPP, contrasts
from .timing import KEYS, RAW, TIMES
from .timing import verify as timing_verify


def close(a, b, atol=3e-11):
    """Require agreement at the precision of the independent score calculation."""
    assert math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=atol), (a, b)


def validate_images(data, out):
    """Independent direct q/RGB replay from the bytes, including every training seed."""
    registry = read(REG)
    idx = {(r["case"], r["method"], r["reference"]): r for r in rows(out / "per-case.csv.gz")}
    assert len(idx) == 120 * len(registry) * 3
    count = 0
    old = None
    by_stage = {s: read(out / (s + "-complete.json")) for s in ALL}
    # Verify every saved receipt and every archived array. No model or render is re-run here.
    for s in ALL:
        plan = out / (s + "-plan.json")
        check(plan, by_stage[s]["plan"])
        v = read(plan)["policy"]
        assert v["lock"] == data.lock and v["methods"] == methods(s)
        checked(v["code"])
        assert len(by_stage[s]["receipts"]) == 120
        scored = read(out / (s + "-scored.json"))
        checked(scored["tables"])
        checked(read(out / (s + "-scoring.json"))["sources"])
    for e in data.cases:
        parent = e["parent"]
        if parent != old:
            refs = data.targets(e)
            old = parent
        case = e["case"]
        y = data.load(e)["beauty"]
        yhash = digest(y)
        denominators = {k: np.sqrt(np.sum((y - t) ** 2) / y.size) for k, t in refs.items()}
        for s in ALL:
            folder = ART / data.split / s / e["case"]
            check(folder / "receipt.json", by_stage[s]["receipts"][case])
            rec = read(folder / "receipt.json")
            assert rec["case"] == e and rec["inputs"]["beauty"] == yhash
            path = folder / "linear.npz"
            check(path, rec["sha256"])
            with np.load(path, allow_pickle=False) as f:
                assert set(f.files) == set(rec["predictions"])
                for name in f.files:
                    pred = f[name]
                    h = digest(pred)
                    assert (
                        pred.shape == y.shape
                        and pred.dtype == np.float32
                        and np.isfinite(pred).all()
                    )
                    for k, target in refs.items():
                        row = idx[case, name, k]
                        assert (
                            h
                            == row["prediction_sha256"]
                            == rec["predictions"][name]["prediction_sha256"]
                        )
                        assert (
                            row["archive_sha256"] == rec["sha256"]
                            and path.as_posix() == row["prediction"]
                        )
                        assert (
                            yhash == row["input_digest"] and digest(target) == row["target_sha256"]
                        )
                        assert (
                            row["status"] == "ok"
                            and row["split"] == data.split
                            and row["uses_reference"] == "False"
                        )
                        err = float(np.sqrt(np.sum(np.square(pred - target)) / pred.size))
                        close(err, row["rgb_rmse"])
                        close(denominators[k], row["raw_rgb_rmse"])
                        if denominators[k]:
                            close(err / denominators[k], row["q"])
                        else:
                            assert not row["q"]
                        count += 1
    assert count == len(idx)
    return count


def paired_test(v):
    # Independent meet-in-the-middle enumeration. Exactly 1,024 × 1,024 signs.
    """Compute the exact two-sided sign test by combining two ten-scene sign sums."""
    signs = np.array(list(product((-1, 1), repeat=10)))
    a = signs @ v[:10]
    b = signs @ v[10:]
    cutoff = abs(math.fsum(v)) - 32 * np.finfo(float).eps * np.abs(v).sum()
    return int((np.abs(a[:, None] + b[None, :]) >= cutoff).sum()) / 1048576


def independent_tables(out):
    # Use dictionaries keyed by ID, ignoring source row order. Average scores and never pixels.
    """Rebuild the paired analysis from individual case scores."""
    by = defaultdict(dict)
    observed = {}
    family = {}
    for v in rows(out / "per-case.csv.gz"):
        name = v["group"]
        seed = v["training_seed"] if v["model_sha256"] else "fixed"
        key = (v["case"], name, v["reference"])
        assert seed not in by[key]
        by[key][seed] = np.array([float(v[m]) if v[m] else np.nan for m in KEEP])
        observed[v["case"]] = (v["parent"], v["spp"])
        family[v["parent"]] = v["family"]
    assert len(observed) == 120
    ordered = sorted(observed)
    parents = sorted(family)
    assert len(parents) == 20 and Counter(family.values()) == {f: 2 for f in set(family.values())}
    scores = {}
    for key, items in by.items():
        assert set(items) in ({"fixed"}, set(map(str, SEEDS)))
        case, g, ref = key
        if "fixed" not in items:
            for s, v in items.items():
                scores[case, g, ref, s] = v
        scores[case, g, ref, "all"] = np.average(list(items.values()), axis=0)

    def score(case, g, r, s):
        """Use the requested training fit or the shared score for an untrained method."""
        return scores[case, g, r, s] if (case, g, r, s) in scores else scores[case, g, r, "all"]

    tested = 0
    parent = {}
    for r in rows(out / "parent.csv.gz"):
        key = r["group"], r["reference"], r["training_seed"]
        p, s = r["parent"], r["spp"]
        case_keys = [
            k for k in ordered if observed[k][0] == p and (s == "both" or s == observed[k][1])
        ]
        a = np.stack([score(k, *key) for k in case_keys])
        assert len(a) == (6 if s == "both" else 3)
        v = a.mean(axis=0)
        v[0] = float(np.nanmean(a[:, 0].reshape(-1, 3), axis=1).mean())
        for m in COUNTS:
            v[KEEP.index(m)] = a[:, KEEP.index(m)].sum()
        for m, x in zip(KEEP, v):
            close(x, r[m])
        assert r["family"] == family[p]
        parent[key, p, s] = v
        tested += 1
    summary_count = 0
    for r in rows(out / "summary.csv"):
        key = r["group"], r["reference"], r["training_seed"]
        values = np.stack([parent[key, p, r["spp"]] for p in parents])
        for i, m in enumerate(KEEP):
            close(r[m], math.fsum(values[:, i]) / (1 if m in COUNTS else 20))
        for sign in SIGNS:
            close(r["output_" + sign], float(r["persistent_" + sign]) + float(r["new_" + sign]))
        summary_count += 1
    pairs = contrasts(read(REP / "selection.json")["winner"])
    keys = set()
    for r in rows(out / "paired.csv.gz"):
        k, s, ref, case = r["contrast"], r["training_seed"], r["reference"], r["case"]
        assert pairs[k] == (r["candidate"], r["baseline"])
        assert (k, s, ref, case) not in keys
        keys.add((k, s, ref, case))
        a, b = [score(case, g, ref, s) for g in pairs[k]]
        assert observed[case] == (r["parent"], r["spp"])
        for metric, x in zip(KEEP, a - b):
            if np.isfinite(x):
                close(r["delta_" + metric], x)
            else:
                assert not r["delta_" + metric]
    expected = {
        (k, s, ref, case)
        for k, (a, b) in pairs.items()
        for ref in REFS
        for case in ordered
        for s in (
            ["all", *map(str, SEEDS)]
            if len(by[case, a, ref]) + len(by[case, b, ref]) > 2
            else ["all"]
        )
    }
    assert keys == expected
    idx = np.random.Generator(np.random.PCG64(74010)).choice(20, (10000, 20), replace=True)
    freqs = np.stack([np.bincount(v, minlength=20) for v in idx]) / 20.0
    pv = {}
    intervals = 0
    for r in rows(out / "effects.csv"):
        k, seed, ref, s, m = (
            r["contrast"],
            r["training_seed"],
            r["reference"],
            r["spp"],
            r["metric"],
        )
        assert pairs[k] == (r["candidate"], r["baseline"])
        a, b = [
            np.array(
                [
                    parent[(g, ref, seed if (ordered[0], g, ref, seed) in scores else "all"), p, s][
                        KEEP.index(m)
                    ]
                    for p in parents
                ]
            )
            for g in pairs[k]
        ]
        d = a - b
        close(np.mean(d), r["delta"])
        close(a.mean(), r["candidate_mean"])
        close(b.mean(), r["baseline_mean"])
        close((1 - a.mean() / b.mean()) * 100, r["gain_pct"])
        assert int(r["wins"]) == np.sum(d < -1e-7) and int(r["losses"]) == np.sum(d > 1e-7)
        assert (
            int(r["ties"]) == np.sum(np.abs(d) <= 1e-7)
            and r["worst_parent"] == parents[int(d.argmax())]
        )
        close(r["worst_delta"], d.max())
        for samples, lo, hi in [
            (freqs @ d, "lower", "upper"),
            (100 * (1 - (freqs @ a) / (freqs @ b)), "gain_lower", "gain_upper"),
        ]:
            limits = np.quantile(samples, [0.025, 0.975])
            close(limits[0], r[lo])
            close(limits[1], r[hi])
            intervals += 1
        if k in ENDPOINTS and (seed, ref, s, m) == ("all", "mean", "both", "q"):
            pv[k] = paired_test(d)
    assert set(pv) == set(ENDPOINTS)
    p = {k: pv.get(k, 1.0) for k in "abcdef"}
    tests = {r["contrast"]: r for r in rows(out / "tests.csv")}
    for k in ENDPOINTS:
        close(pv[k], tests[k]["p_exact"])
        if k != "primary":
            rank = sorted(p, key=p.get)
            adjusted = min(
                1.0, max(p[t] * (6 - i) for i, t in enumerate(rank) if i <= rank.index(k))
            )
            close(adjusted, tests[k]["p_holm"])
    assert (
        not tests["primary"]["p_holm"]
        and tests["e"]["status"] == "deferred"
        and not tests["e"]["p_exact"]
    )
    close(1, tests["e"]["p_for_holm"])
    return dict(
        parent_scores=tested,
        summary=summary_count,
        paired=len(keys),
        independent_intervals=intervals,
        exact=pv,
    )


def timing(out):
    """Cross-check reported timing summaries against replay evidence."""
    d = out / "timing"
    check_info = timing_verify(out.name)
    candidates = {(r["parent"], r["key"], r["reference"]): r for r in rows(d / "scenes.csv")}
    samples = list(rows(d / "timings.csv"))
    native = list(rows(d / "native.csv"))
    for (p, k, ref), v in candidates.items():
        ts = [r for r in samples if r["key"] == k and r["parent"] == p]
        assert len(ts) == 9
        # Each render seed has three timing repetitions. Take the middle time within a seed before
        # taking the middle of the three seeds.
        for field in TIMES:
            a = sorted(
                sorted(float(r[field]) for r in ts if int(r["repeat"]) == s)[1] for s in (1, 2, 3)
            )[1]
            close(v[field], a)
        errors = [
            float(r["rgb_rmse"])
            for r in native
            if r["key"] == k and r["parent"] == p and r["reference"] == ref
        ]
        assert len(errors) == 3
        close(v["rgb_rmse"], sum(errors) / 3)
        b = candidates[p, RAW, ref]
        dt = float(v["total_s"]) - float(b["total_s"])
        de = float(v["rgb_rmse"]) - float(b["rgb_rmse"])
        assert int(v["time_miss"]) == (dt > 0) and int(v["joint_miss"]) == (dt > 0 or de > 0)
        close(v["overrun_s"], max(0.0, dt))
    for v in rows(d / "summary.csv"):
        same = [r for (p, k, f), r in candidates.items() if k == v["key"] and f == v["reference"]]
        for k in (*TIMES, "rgb_rmse"):
            close(v[k], np.mean([float(r[k]) for r in same]))
        for k in ("time_miss", "error_miss", "joint_miss"):
            assert int(v[k]) == sum(int(r[k]) for r in same)
    return {k: v for k, v in check_info.items() if k != "hashes"}


def verify(split, offline=False):
    """Verify image, analysis and timing records for the requested split."""
    assert split in (AUDIT, TEST)
    begin = time.perf_counter()
    data = Reader(split)
    out = REP / split
    info = read(out / "coverage.json")
    assert info["missing"] == info["deferred"] == info["failed"] == info["raw_zero"] == 0
    assert info["attempted"] == info["verified"] == info["expected"] == 4560
    assert set(info["per_method"].values()) == {120} and len(info["per_method"]) == 38
    assert info["output_total_checks"] == 27360
    checked(info["score_files"])
    checked(read(out / "analysis.json")["hashes"])
    checked(read(out / "figures.json"))
    print("Image verification", split, now(), flush=True)
    n = validate_images(data, out)
    assert n == 13680
    print("Statistics verification", split, now(), flush=True)
    stats = independent_tables(out)
    timed = timing(out)
    if split == AUDIT:
        parity = [read(out / (s + "-complete.json")) for s in STAGES if s != "trained"]
        assert sum(x["comparisons"] for x in parity) == 1560
        assert max(read(out / "optix-complete.json")["audit_rms"]) <= 1e-6
        for stage in STAGES:
            r = read(out / (stage + "-resume.json"))
            assert r["loaded"] and max(r["repeat_rms"].values()) <= 1e-6
    checked(read(REP / "tests.json")["sources"])
    assert read(REP / "tests.json")["passed"] >= 122
    artifacts = [p for p in out.rglob("*") if p.is_file() and p != out / "verification.json"]
    result = dict(
        split=split,
        lock=data.lock,
        passed=True,
        observations=120,
        methods=38,
        images=4560,
        score_replays=n,
        stats=stats,
        timing=timed,
        artifacts=hashes(artifacts),
    )
    if offline:
        saved = read(out / "verification.json")
        assert all(saved[k] == v for k, v in result.items())
    else:
        write(
            out / "verification.json",
            dict(**result, seconds=time.perf_counter() - begin, **state()),
        )
    print(split, "verified", n, stats, timed["timed_runs"], state(), flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], "--offline" in sys.argv)
