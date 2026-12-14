"""Independent replay, pixel, linkage and pair checks for the E06 report."""

import csv
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import shuffle_map
from admmdenoising.studies.pooled_variance.metrics import observation
from admmdenoising.studies.pooled_variance.report import ci

from .adapters import backend
from .design import design
from .engine import Maps, array_hash, conditions, digest, execute, preprocessing, weight
from .match import ready, rows_for, subset
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    ID,
    LOCAL,
    PREV,
    REPORT,
    cases,
    check_run,
    immutable,
    load,
    read_json,
    require,
    sha256,
    verify_lock,
    write_json,
)
from .store import score


def read(path):
    """Stream archived CSV rows for independent checks."""
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def replay(m):
    """Force new inference on a resumed case without consulting its cached scores."""
    from admmdenoising.studies.pooled_variance.engine import predict

    e = next(x for x in cases(DEV) if x["case"] == "glossy-gallery/08spp-r1")
    chosen = [] if m == "none" else ([m, "oidn"] if m == "oidn-rgb" else [m])
    jobs = subset(ready(chosen), m)
    rec, folder = next((r, f) for x, r, f in rows_for(m, "matched") if x == e)
    require(folder / "arrays.npz", rec["arrays_sha256"])
    rows = {r["method"]: r for r in rec["results"]}
    fresh = Counter()
    bundle, _ = load(e)
    with backend(m) as (state, setup), np.load(folder / "arrays.npz") as arrays:

        def check(iterator):
            """Compare replayed pixels and trace fields while allowing elapsed times to vary."""
            for r, z, t, _ in iterator:
                k = r["method"]
                stored = rows.pop(k)
                assert all(
                    stored[j] == r[j]
                    for j in ("prediction_sha256", "c_sha256", "w_sha256", "input_digest")
                ), k
                assert np.array_equal(arrays[stored["array"]], z)
                for a, b in zip(rec["traces"][r["trajectory_id"]], t):
                    assert all(a[key] == v for key, v in b.items() if not key.endswith("seconds"))
                fresh[stored.get("source_run", "computed")] += 1

        check(execute(state, bundle, [j for j in jobs if j["solver"] not in ("blend", "repeat")]))
        prior = [j for j in jobs if j["solver"] in ("blend", "repeat")]
        if prior:
            check(predict(bundle, prior, *state))
    assert not rows and len(jobs) == sum(fresh.values())
    immutable(
        REPORT / "replay" / (m + ".json"),
        dict(
            case=e["case"],
            by_source=fresh,
            exact=len(jobs),
            archive=rec["arrays_sha256"],
            code=sha256(Path(__file__)),
        ),
    )
    print("Exact resumed replay", m, len(jobs), flush=True)


def pixels(m, split):
    """Check saved arrays and case metadata for one model on the requested split."""
    phase = "locked" if split == AUDIT else "matched"
    stats = Counter()
    methods = {
        r["method"]: r
        for r in read_json(REPORT / "method-registry.json")["methods"]
        if r["model"] == m
    }
    for i, (e, rec, folder) in enumerate(rows_for(m, phase, True)):
        # All arrays are verified, with a fresh full metric check on both sample
        # budgets for every physical configuration on each split.
        test = i in (0, 3)
        if test:
            bundle, refs = load(e)
            assert rec["target_sha256"] == {k: digest(v) for k, v in refs.items()}
            maps = Maps(bundle)
            ev = dict(observation(bundle, refs))
        with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
            assert set(arrays.files) == {r["array"] for r in rec["results"]}
            assert len(methods) == len(rec["results"])
            grouped = defaultdict(dict)
            for r in rec["results"]:
                method = methods[r["method"]]
                assert all(r[k] == v for k, v in method.items())
                im = arrays[r["array"]]
                assert (
                    im.dtype == np.float32 and im.shape == (256, 256, 3) and np.isfinite(im).all()
                )
                assert digest(im) == r["prediction_sha256"] and digest(im)[:24] == r["array"]
                stats["pixel_hashes"] += 1
                assert len(rec["traces"][r["trajectory_id"]]) >= r["step"]
                assert r["status"] == "ok" and set(r["scores"]) == {"mean", "A", "B"}
                k = (r["rho"], r["step"], r["sigma_255"], r["conditioning"])
                if r["solver"] == "pool-shuffled":
                    assert r["permutation"] not in grouped[k]
                    grouped[k][r["permutation"]] = r
                if test:
                    c, _ = conditions(maps, r)
                    w = weight(maps, r)
                    assert r["input_digest"] == digest(bundle["beauty"])
                    assert r["w_sha256"] == array_hash(w) and r["c_sha256"] == array_hash(c)
                    if w is not None:
                        assert (
                            abs(w.mean(dtype=float) - r["rho"]) < 1e-6
                            and w.min() > 0
                            and np.isfinite(w).all()
                        )
                    stats["C_W_checks"] += 1
                    flags = preprocessing(bundle, r["solver"])[-1]
                    for ref, z in ev.items():
                        assert r["scores"][ref] == score(z, im, flags), (r["method"], e["case"])
                        err = float(np.sqrt(np.mean((im - refs[ref]) ** 2)))
                        raw = float(np.sqrt(np.mean((bundle["beauty"] - refs[ref]) ** 2)))
                        assert (
                            err == r["scores"][ref]["rgb_rmse"]
                            and raw == r["scores"][ref]["raw_rgb_rmse"]
                        )
                        assert r["scores"][ref]["q"] == err / raw
                        stats["fresh_scores"] += 1
            # A shuffle average is comparable across methods only if every group includes exactly
            # the registered seeds.
            for k, shuffles in grouped.items():
                assert sorted(shuffles) == CFG["shuffles"]
                matching = [
                    v
                    for v in rec["results"]
                    if (v["rho"], v["step"], v["sigma_255"], v["conditioning"]) == k
                ]
                assert len({v["c_sha256"] for v in matching}) == 1
                assert {
                    "scalar",
                    "firefly",
                    "pooled",
                    "flat",
                    "fire-shuffled",
                    "pool-shuffled",
                } <= {v["solver"] for v in matching}
                assert len({v["input_digest"] for v in matching}) == 1
                stats["five_seed_groups"] += 1
            stats["cases"] += 1
    return stats


def tables(reg, lock):
    """Rebuild all per-observation pairs from exported scores, independent of NumPy report arrays."""
    score_fields = (
        "q",
        "rgb_rmse",
        "dim_rmse",
        "highlight_rmse",
        "dim_bias",
        "highlight_bias",
        "lost_highlights",
        "output_over_n",
    )
    hashes = Counter()
    totals = {}
    ids = {m["method"]: j for j, m in enumerate(reg["methods"])}
    pids = {k: i for i, k in enumerate(reg["pairs"])}

    def parse(d):
        """Resolve both sides and any interaction to physical method indices."""
        return (
            [ids[v] for v in d["candidate"]],
            [ids[v] for v in d["baseline"]],
            [ids[v] for v in d["interaction"]] if d["interaction"] else None,
        )

    plan = {k: parse(p) for k, p in reg["pairs"].items()}
    references = ("mean", "A", "B")
    for split in (DEV, AUDIT):
        n = len(cases(split))
        totals[split] = dict(
            values=np.full((n, 3, len(ids), len(score_fields)), np.nan),
            groups={e["case"]: i for i, e in enumerate(cases(split))},
            pair=np.full((n, 3, len(pids), 2), np.nan),
        )
    for r in read(REPORT / "per-case.csv.gz"):
        t = totals[r["split"]]
        i, j, k = t["groups"][r["case"]], references.index(r["reference"]), ids[r["method"]]
        assert r["status"] == "ok" and r["run"] == ID
        assert not np.isfinite(t["values"][i, j, k, 0])
        assert float(r["q"]) == float(r["rgb_rmse"]) / float(r["raw_rgb_rmse"])
        t["values"][i, j, k] = [float(r[name]) for name in score_fields]
        hashes["unique_scores"] += 1
    for r in read(REPORT / "paired.csv.gz"):
        t = totals[r["split"]]
        i, j, k = t["groups"][r["case"]], references.index(r["reference"]), pids[r["contrast"]]
        assert not np.isfinite(t["pair"][i, j, k, 0])
        a, b, other = plan[r["contrast"]]
        metric = t["values"][i, j]
        x = metric[a[0]]
        y = sum((metric[p] for p in b)) / len(b)
        if other:
            x = x - metric[other[0]]
            y = y - metric[other[1]]
        for l, key in enumerate(score_fields):
            assert abs(x[l] - float(r["candidate_" + key])) < 1e-11
            assert abs(y[l] - float(r["baseline_" + key])) < 1e-11
            assert abs(x[l] - y[l] - float(r["delta_" + key])) < 1e-11
            if len(b) == 5:
                assert min(metric[p, l] for p in b) == float(r["shuffle_min_" + key])
                assert max(metric[p, l] for p in b) == float(r["shuffle_max_" + key])
        if len(b) == 5:
            hashes["five_score_means"] += 1
        t["pair"][i, j, k] = [x[0], y[0]]
        hashes["unique_pairs"] += 1
    for split, t in totals.items():
        assert np.isfinite(t["pair"]).all() and np.isfinite(t["values"]).all()
        assert t["pair"].size // 2 == lock["expected"][split]["pairs"]
        assert t["values"].size // len(score_fields) == lock["expected"][split]["scores"]
    seen = set()
    for r in read(REPORT / "effects.csv"):
        split = r["split"]
        key = split, r["reference"], r["contrast"], r["spp"]
        assert key not in seen
        seen.add(key)
        entries = cases(split)
        x = totals[split]["pair"][:, references.index(r["reference"]), pids[r["contrast"]]]
        by = defaultdict(list)
        for e, row in zip(entries, x):
            if int(r["spp"]) in (0, e["spp"]):
                by[e["parent"]].append(row)
        parents = np.array([np.mean(by[k], 0) for k in sorted(by)])
        obs = np.concatenate(list(by.values()))
        assert int(r["parents"]) == len(parents) and int(r["observations"]) == len(obs)

        def check_counts(v, prefix):
            """Recount win, tie and loss categories from paired differences."""
            diff = v[:, 0] - v[:, 1]
            for k, c in zip(
                ("wins", "ties", "losses"), (diff < -1e-7, abs(diff) <= 1e-7, diff > 1e-7)
            ):
                assert int(r[prefix + k]) == int(c.sum())

        check_counts(parents, "parent_")
        check_counts(obs, "")
        a, b = parents.mean(0)
        assert abs(float(r["delta_q"]) - (a - b)) < 1e-12
        if r["gain_q"]:
            assert abs(float(r["gain_q"]) - 100 * (1 - a / b)) < 1e-10
        if (
            r["spp"] == "0"
            and r["reference"] == "mean"
            and r["kind"] in ("guides", "fixed", "matched")
        ):
            lo, hi, gl, gh = ci(parents)
            assert (
                abs(lo - float(r["lo_delta_q"])) < 1e-11
                and abs(hi - float(r["hi_delta_q"])) < 1e-11
            )
            if r["gain_q"]:
                assert (
                    abs(gl - float(r["lo_gain_q"])) < 1e-9
                    and abs(gh - float(r["hi_gain_q"])) < 1e-9
                )
            hashes["E05_interval_checks"] += 1
    assert len(seen) == len(pids) * 18
    hashes["aggregate_pairs"] = len(seen)
    return hashes


def verify():
    """Reconcile case evidence, iteration counts and report tables against the lock."""
    lock = verify_lock()
    check_run()
    reg = read_json(REPORT / "method-registry.json")
    selected = ready(lock["supported"])
    assert design(selected) == reg
    counts = {}
    for m in [*lock["supported"], "none"]:
        for split in (DEV, AUDIT):
            counts[m + "/" + split] = pixels(m, split)
            print(m, split, counts[m + "/" + split], flush=True)
    resume = {m: read_json(REPORT / "replay" / (m + ".json"))["exact"] for m in [*LOCAL, "none"]}
    checks = tables(reg, lock)
    for name in ("traces.csv.gz", "grid-traces.csv.gz"):
        checks[name] = sum(1 for _ in read(REPORT / name))
    assert checks["traces.csv.gz"] == sum(
        v["steps"] for v in read_json(REPORT / "coverage.json")["actual"].values()
    )
    combined = sum(counts.values(), Counter())
    assert combined["pixel_hashes"] == 180 * len(reg["methods"])
    assert combined["fresh_scores"] == 12 * len(reg["methods"])
    verification = dict(
        verified_pixels=counts,
        totals=combined,
        table_checks=checks,
        resumed_continuous_parity=resume,
        lock=sha256(REPORT / "lock.json"),
        methods=len(reg["methods"]),
        aliases=len(reg["aliases"]),
        contrasts=len(reg["pairs"]),
    )
    write_json(REPORT / "verification.json", verification)
    print(checks, combined, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for model in sys.argv[1:]:
            replay(model)
    else:
        verify()
