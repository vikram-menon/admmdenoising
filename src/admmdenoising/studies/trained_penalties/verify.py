"""Independent E11 reductions from the exported CSV. The offline mode also reopens every archive."""

import sys
import time
from collections import Counter, defaultdict

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test.data import (
    check,
    checked,
    hashes,
    now,
    read,
    rows,
    sha256,
    write,
)

from . import stats as stats
from .export import export
from .figures import generate
from .run import failure
from .sources import REFS, SEEDS, TEST, C, load, path


def compare_table(p, expected):
    """Require exported rows to match the regenerated fields in the same order."""
    n = 0
    for a, b in zip(rows(p), expected, strict=True):
        assert set(b) <= set(a)
        for k, x in a.items():
            y = "" if b.get(k) is None else str(b[k])
            assert x == y, (p, n, k, x, y)
        n += 1
    return n


def contrasts(out, entries):
    """Index each arm separately. Bootstraps directly index parents, without the analysis count matrix."""
    effects = {
        (r["contrast"], r["reference"], r["spp"], r["metric"]): r for r in rows(out / "effects.csv")
    }
    summaries = {
        (r["arm"], r["reference"], r["spp"]): r
        for r in rows(out / "summary.csv")
        if r["training_seed"] == "all"
    }
    scenes = {
        (r["contrast"], r["reference"], r["spp"], r["parent"]): r
        for r in rows(out / "by-parent.csv.gz")
    }
    raw = defaultdict(dict)
    ids = set()
    parents = sorted({r["parent"] for r in entries})
    keys = Counter()
    for r in rows(out / "per-case.csv.gz"):
        contrast_id = (r["arm"], r["reference"], r["case"])
        s = r["training_seed"]
        a = r["arm"]
        assert r["split"] == TEST and r["status"] == "ok" and s not in raw[contrast_id]
        assert r["zero_denominator"] == "False" and r["map_replicate"] == "1"
        assert r["origin"] == ("new" if a in ("S", "F", "P") else "E10")
        assert r["case"] == f"{r['parent']}/{int(r['spp']):02d}spp-r{r['repeat']}"
        assert int(r["step"]) == {"O": 1, "OIDN": 1, "OptiX": 1, "Raw": 0}.get(a, 8)
        if a in ("S", "F", "P"):
            assert (
                float(r["rho"]) == 0.5 and r["sigma_255"] == "15" and r["conditioning"] == "spatial"
            )
            assert float(r["alpha_W"]) == (0 if a == "S" else 0.9) and r["alpha_C"] == "0.9"
        raw[contrast_id][s] = np.array([float(r[f]) for f in stats.TESTED])
        ids.add((r["prediction"], r["array"]))
        keys[a, r["reference"]] += 1
    assert len(ids) == 2160 and len(raw) == 8 * 3 * 120
    assert all(keys[a, t] == n for a, n in C["expected_images"].items() for t in REFS)
    for (arm, ref, case), r in raw.items():
        assert set(r) == ({"62026", "62027", "62028"} if C["expected_images"][arm] == 360 else {""})
    pairs = Counter()
    paired_ids = set()
    for row in rows(out / "paired.csv.gz"):
        c, t, i, s = (row[k] for k in ("contrast", "reference", "case", "training_seed"))
        a, b = c.split("-")
        assert (c, t, i, s) not in paired_ids
        paired_ids.add((c, t, i, s))
        pairs[c, t, row["level"]] += 1
        for arm, label in ((a, "candidate"), (b, "baseline")):
            group = raw[arm, t, i]
            if s == "all":
                assert row["level"] == "case"
                expected = np.mean(list(group.values()), axis=0)
            else:
                assert row["level"] == "fit" and len(group) == 3
                expected = group[s]
            for k, f in enumerate(("q", "rgb_rmse")):
                assert abs(float(row[f + "_" + label]) - expected[k]) < 1e-12
    labels = {}
    for c in C["contrasts"]:
        fits = 360 if c.split("-")[1] in ("O", "S", "F", "F1") else 0
        assert all(pairs[c, t, "case"] == 120 and pairs[c, t, "fit"] == fits for t in REFS)
        labels[c] = dict(
            per_reference_fit_pairs=fits, per_reference_case_pairs=120, parents=20, references=3
        )
    assert len(paired_ids) == 12600
    assert len(parents) == 20
    indices = np.random.default_rng(74011).choice(20, size=(10000, 20), replace=True)
    gap, comparisons, intervals = 0.0, 0, 0

    def same(x, y):
        """Check differences against the numerical replay tolerance."""
        nonlocal gap, comparisons
        delta = abs(float(x) - float(y))
        assert delta <= 1e-9, (x, y, delta)
        gap = max(gap, delta)
        comparisons += 1

    # Per-parent count and excess totals are sums. All other fields are averages.
    summed = np.array(
        [k.startswith(("output_", "new_", "excess_", "persistent_", "lost_")) for k in stats.TESTED]
    )
    for ref in REFS:
        for spp in ("both", "8", "32"):
            batch = {
                p: [
                    r["case"]
                    for r in entries
                    if r["parent"] == p and (spp == "both" or str(r["spp"]) == spp)
                ]
                for p in parents
            }
            n = 6 if spp == "both" else 3
            assert all(len(b) == n for b in batch.values())
            point, bootstrap, per_parent = {}, {}, {}
            for a in C["expected_images"]:
                z = np.stack(
                    [
                        np.stack([np.mean(list(raw[a, ref, i].values()), axis=0) for i in batch[p]])
                        for p in parents
                    ]
                )
                block = z.mean(axis=1)
                block[:, summed] = z[:, :, summed].sum(axis=1)
                per_parent[a] = block
                avg = block.mean(axis=0)
                avg[summed] = block[:, summed].sum(axis=0)
                point[a] = avg
                # Sample one metric at a time to bound peak memory independently of the field count.
                bootstrap[a] = np.column_stack(
                    [
                        (
                            block[indices, j].sum(axis=1)
                            if summed[j]
                            else block[indices, j].mean(axis=1)
                        )
                        for j in range(len(stats.TESTED))
                    ]
                )
                for k, val in zip(stats.TESTED, avg, strict=True):
                    same(val, summaries[a, ref, spp][k])
            for c in C["contrasts"]:
                a, b = c.split("-")
                changes = bootstrap[a] - bootstrap[b]
                ci = np.quantile(changes, [0.025, 0.975], axis=0)
                for j, k in enumerate(stats.TESTED):
                    r = effects[c, ref, spp, k]
                    same(point[a][j], r["candidate"])
                    same(point[b][j], r["baseline"])
                    same(point[a][j] - point[b][j], r["delta"])
                    same(ci[0, j], r["lo"])
                    same(ci[1, j], r["hi"])
                    intervals += 1
                    for i, p in enumerate(parents):
                        same(
                            per_parent[a][i, j] - per_parent[b][i, j],
                            scenes[c, ref, spp, p][k + "_delta"],
                        )
                    if k in ("q", "rgb_rmse"):
                        same(100 * (point[b][j] - point[a][j]) / point[b][j], r["gain_pct"])
                        # Use each draw's own baseline for percentage gain. Dividing by the overall
                        # mean would omit variation in the denominator.
                        ratio = -100 * changes[:, j] / bootstrap[b][:, j]
                        assert np.isfinite(ratio).all() and int(r["undefined_draws"]) == 0
                        l, u = np.quantile(ratio, [0.025, 0.975])
                        same(l, r["gain_lo"])
                        same(u, r["gain_hi"])
                        intervals += 1
                        d = per_parent[a][:, j] - per_parent[b][:, j]
                        assert [int(r[x]) for x in ("wins", "ties", "losses")] == [
                            int((d < -1e-7).sum()),
                            int((abs(d) <= 1e-7).sum()),
                            int((d > 1e-7).sum()),
                        ]
                        assert r["worst_parent"] == parents[np.argmax(d)]
    return dict(
        pairs=labels,
        unique_pairs=len(paired_ids),
        unique_predictions=len(ids),
        comparisons=comparisons,
        intervals=intervals,
        max_abs=gap,
        seed=74011,
        draws=10000,
        cases=120,
        parents=20,
        distinct_families=len({r["family"] for r in entries}),
    )


def verify(run, offline=False):
    """Validate coverage, archive evidence and paired results for the recorded run."""
    start = time.perf_counter()
    out = path(run)
    h, v = load(run)
    a = read(out / "archive-checks.json")
    checked(a["result"]["hashes"])
    check(source_file("e11_export.py"), a["source"])
    check(out / "production.json", a["result"]["production"])
    if offline:
        export(run, True)
    tests = read(out / "tests.json")
    checked(tests["sources"])
    assert not tests["skipped"] and not tests["failures"] and tests["new"] >= 10
    analysis = read(out / "analysis.json")
    check(source_file("e11_stats.py"), analysis["source"])
    checked(analysis["hashes"])
    assert h == a["result"]["lock"] == analysis["lock"]
    assert isinstance(read(out / "failures.json"), list)
    assert (a["result"]["inputs"], a["result"]["references"], a["result"]["manifests"]) == (
        120,
        40,
        20,
    )
    again = stats.analyze(stats.read_matrix(out, v["cases"]), v["cases"])
    n = {p: compare_table(out / p, z) for p, z in again.items()}
    assert n == analysis["counts"]
    del again
    print("Reproduced analysis tables", n, flush=True)
    validation = contrasts(out, v["cases"])
    assert validation["distinct_families"] == 10
    check(source_file("e11_figures.py"), read(out / "figures.json")["source"])
    figs = generate(run, verify=True)
    assert len(figs["figures"]) == 3 and len(figs["crops"]) == 6
    print("Recomputed images, intervals and effects", validation, flush=True)
    ar = a["result"]
    actual = dict(
        parents=validation["parents"],
        cases=validation["cases"],
        fits=len(v["models"]),
        images=validation["unique_predictions"],
        new=ar["new"],
        reused=ar["reused"],
        scores=ar["score_replays"],
        traces=ar["step_rows"],
        calls=ar["new_calls"],
    )
    assert (
        actual == C["expected"]
        and ar["images_by_arm"] == C["expected_images"]
        and not ar["zero_denominators"]
    )
    coverage = dict(
        split=TEST,
        expected=C["expected"],
        verified=actual,
        per_arm=ar["images_by_arm"],
        scores_per_arm={a: n * 3 for a, n in ar["images_by_arm"].items()},
        pairs=validation["pairs"],
        duplicate_keys=0,
        missing=[],
        failed_cells=0,
        cache_hits=1080,
        first_call_images=360,
        logical_cached_steps=ar["cached_step_rows"],
        pilot_cases_reused=2,
        unsupported_q=ar["zero_denominators"],
    )
    if offline:
        assert read(out / "coverage.json") == coverage
        record = read(out / "verification.json")
        assert record["passed"] and record["independent"] == validation
        checked(record["hashes"])
        close = read(out / "closeout.json")
        checked(close["hashes"])
        print(
            "Offline verification passed",
            run,
            round(time.perf_counter() - start, 2),
            "seconds",
            flush=True,
        )
    else:
        write(out / "coverage.json", coverage, replace=True)
        files = [
            out / k
            for k in (
                "run.json",
                "run-sha256.json",
                "pilot.json",
                "production.json",
                "archive-checks.json",
                "tests.json",
                "analysis.json",
                "figures.json",
                "crops.csv",
                "failures.json",
                "coverage.json",
            )
        ]
        write(
            out / "verification.json",
            dict(
                run=run,
                utc=now(),
                lock=h,
                passed=True,
                command=sys.orig_argv,
                coverage=coverage,
                archives=ar,
                tests={k: tests[k] for k in ("passed", "new", "earlier", "skipped", "failures")},
                independent=validation,
                reproduced_tables=n,
                reproduced_figures=3,
                reproduced_crop_selections=6,
                historical_checks=v["provenance"],
                hashes=hashes(
                    [*files, source_file("e11_verify.py"), *list((out / "figures").glob("*.png"))]
                ),
                elapsed_s=time.perf_counter() - start,
            ),
            replace=True,
        )


if __name__ == "__main__":
    run = sys.argv[1]
    if sys.argv[2:] == ["--offline"]:
        verify(run, True)
    else:
        assert len(sys.argv) == 2
        try:
            verify(run)
        except BaseException:
            failure(run)
            raise
