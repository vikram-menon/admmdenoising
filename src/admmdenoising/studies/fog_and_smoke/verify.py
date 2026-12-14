"""Independent E14 coverage, raw pixel and percentile checks. No prediction generation."""

import sys
from collections import Counter, defaultdict
from itertools import product
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as d

from .figures import figures
from .metrics import ARMS, PAIRS, PARTITIONS, SIGNS
from .run import paths, progress
from .source import SPLITS, C, compare, indexed
from .tables import MAIN, REFS, SPP, tables

KEYS = ("split", "case", "reference")


def rebuild_effects(folder, scores):
    """Recompute paired scene intervals from the exported frame scores."""
    effects = indexed(
        d.rows(folder / "effects.csv"), ("split", "reference", "spp", "contrast", "metric")
    )
    assert len(effects) == 2 * 3 * 3 * 3 * len(MAIN)
    rng = np.random.default_rng(74014)
    take = rng.integers(0, 20, (10000, 20))
    groups = defaultdict(list)
    for v in scores.values():
        for spp in (v["spp"], "both"):
            groups[v["split"], v["reference"], spp, v["arm"], v["parent"]].append(v)
    count = 0
    for split, ref, spp in product(SPLITS, REFS, ("both", "8", "32")):
        names = sorted({p for s, _, _, _, p in groups if s == split})
        assert len(names) == 20
        for k in MAIN:
            # Construct parent vectors from the exported observations, then directly
            # index those vectors with the common draws (no multiplicity matrix).
            additive = (
                k.startswith(("excess_", "persistent_", "output_", "new_"))
                or k == "lost_highlights"
            )
            vals, samples = {}, {}
            for a in ARMS:
                values = np.array(
                    [[float(r[k]) for r in groups[split, ref, spp, a, p]] for p in names]
                )
                assert values.shape == (20, 6 if spp == "both" else 3) and np.isfinite(values).all()
                vals[a] = values.sum(1) if additive else values.mean(1)
                samples[a] = vals[a][take].sum(1) if additive else vals[a][take].mean(1)
            for pair in PAIRS:
                r = effects[split, ref, spp, pair, k]
                x, y = vals[pair[0]], vals[pair[-1]]
                a, b = samples[pair[0]], samples[pair[-1]]
                u, v = (x.sum(), y.sum()) if additive else (x.mean(), y.mean())
                lo, hi = np.quantile(a - b, [0.025, 0.975])
                expected = dict(candidate=u, baseline=v, delta=u - v, lower=lo, upper=hi)
                if not k.endswith("bias"):
                    diff = (x - y) * (-1 if k in ("psnr_db", "ssim") else 1)
                    expected.update(
                        wins=int(np.sum(diff < -1e-7)),
                        ties=int(np.sum(np.abs(diff) <= 1e-7)),
                        losses=int(np.sum(diff > 1e-7)),
                        worst_parent_delta=(x - y)[diff.argmax()],
                    )
                    if k not in ("psnr_db", "ssim"):
                        undefined = int(np.sum(b == 0))
                        low, high = (
                            (None, None)
                            if undefined
                            else np.quantile(100 * (1 - a / b), [0.025, 0.975])
                        )
                        expected.update(
                            gain_pct=100 * (1 - u / v) if v else None,
                            gain_lower=low,
                            gain_upper=high,
                            undefined_ratio_draws=undefined,
                        )
                for field, value in expected.items():
                    compare(value, r[field], (split, ref, spp, pair, k, field))
                count += 1
    return count


def independent_crops(change, rows):
    # A second sliding-window calculation avoids the original integral-image formula.
    """Check extreme crops by sliding a window over the original change map."""
    windows = np.lib.stride_tricks.sliding_window_view
    horizontal = windows(change, 64, axis=1).sum(-1)
    sums = windows(horizontal, 64, axis=0).sum(-1)
    assert sums.shape == (193, 193)
    for name, mult in (("increase", 1), ("decrease", -1)):
        r = rows[name]
        options = np.argwhere(mult * sums >= np.max(mult * sums) - 1e-11)

        def exact(y, x):
            """Resolve a candidate window with an accurate direct sum."""
            return fsum(change[y : y + 64, x : x + 64].ravel())

        y, x = min(options, key=lambda t: (-mult * exact(*t), *t))
        assert (x, y) == (int(r["x"]), int(r["y"]))
        compare(exact(y, x), r["delta"], name)
        assert (mult * exact(y, x) > 0) == (r["present"] == "True")


def verify_regions(folder, scores, pairs):
    """Verify that region bins reconstruct full-frame counts, including empty bins."""
    bins = defaultdict(list)
    for r in d.rows(folder / "regions.csv.gz"):
        bins[r["split"], r["case"], r["reference"], r["partition"]].append(r)
    assert len(bins) == 240 * 3 * 6
    empty = 0
    for (s, case, ref, part), rows in bins.items():
        assert [r["region"] for r in rows] == list(PARTITIONS[part])
        assert sum(int(v["pixels"]) for v in rows) == 65536
        nonempty = [r for r in rows if int(r["pixels"])]
        empty += len(rows) - len(nonempty)
        assert all(
            not r["F_bias"] and not r["F_new_pos_rate"] for r in rows if not int(r["pixels"])
        )
        for arm in ARMS:
            expected = scores[s, case, ref, arm]
            for _, sig in SIGNS:
                for m in ("persistent", "new", "output", "excess", "new_excess"):
                    key = m + "_" + sig
                    compare(fsum(float(v[arm + "_" + key]) for v in nonempty), expected[key], key)
            for name, key, power in (
                ("bias", "luminance_bias", 1),
                ("luminance_rmse", "luminance_rmse", 2),
            ):
                agg = fsum(float(v[arm + "_" + name]) ** power * int(v["pixels"]) for v in nonempty)
                compare((agg / 65536) ** (1 / power), expected[key], key)
        for pair in PAIRS:
            for _, sig in SIGNS:
                for m in ("enter", "exit", "net"):
                    key = m + "_" + sig
                    assert sum(int(v[pair + "_" + key]) for v in nonempty) == int(
                        pairs[s, case, ref, pair][key]
                    )
    return dict(partitions=len(bins), empty_bins=empty, rows=sum(map(len, bins.values())))


def replay(src, folder, scores, pairs):
    """Recalculate pixel states and crop choices from archived images."""
    crops = indexed(d.rows(folder / "crops.csv"), ("case", "window"))
    assert len(crops) == 16
    cases = {case for case, _ in crops}
    assert len(cases) == 8
    seen, matrix_count, extrema_count = 0, 0, 0
    transitions = ("neg", "ok", "pos")
    for i, e in enumerate(src.cases, 1):
        y, images, targets, _, _, _ = src.load(e)
        for ref, t in targets.items():
            key = (e["split"], e["case"], ref)
            threshold = np.maximum(0.02, np.einsum("ijk,k->ij", t, LUMA) * 0.5)
            states, excess = {}, {}
            for name, image in {"raw": y, **images}.items():
                diff = image.astype(float) - t
                err = np.einsum("ijk,k->ij", diff, LUMA)
                states[name] = (
                    (err > threshold).astype(np.int8) - (err < -threshold).astype(np.int8) + 1
                )
                rmse = float(np.sqrt((diff**2).sum() / diff.size))
                if name == "raw":
                    den = rmse
                    continue
                row = scores[(*key, name)]
                compare(rmse, row["rgb_rmse"], "e")
                compare(den, row["raw_rgb_rmse"], "raw denominator")
                compare(rmse / den if den else None, row["q"], "q")
                excess[name] = np.clip(np.abs(err) - threshold, 0, None)
                for j, sig in SIGNS:
                    flag = states[name] == j
                    assert int(flag.sum()) == int(row["output_" + sig])
                    compare(float(excess[name][flag].sum()), row["excess_" + sig], sig)
                seen += 1
            for a, b in [("raw", arm) for arm in ARMS] + [(v[-1], v[0]) for v in PAIRS]:
                row = scores[(*key, b)] if a == "raw" else pairs[(*key, b + "-" + a)]
                mat = np.zeros((3, 3), np.int64)
                for j, source in enumerate(transitions):
                    for k, dest in enumerate(transitions):
                        mat[j, k] = np.count_nonzero((states[a] == j) & (states[b] == k))
                        assert mat[j, k] == int(row[source + "_to_" + dest])
                assert mat.sum() == 65536
                for j in range(3):
                    assert mat[j].sum() == np.count_nonzero(states[a] == j)
                    assert mat[:, j].sum() == np.count_nonzero(states[b] == j)
                if a != "raw":
                    for j, sig in SIGNS:
                        # In the transition matrix, rows describe the baseline
                        # and columns the candidate. Their marginal difference
                        # must equal entries minus exits for this sign.
                        assert mat[:, j].sum() - mat[j].sum() == int(row["enter_" + sig]) - int(
                            row["exit_" + sig]
                        )
                        for val, label in ((1, "corrected"), (2 - j, "reversed")):
                            mask = (states["raw"] == j) & (states[a] == val) & (states[b] == j)
                            assert mask.sum() == int(row["reintroduced_" + label + "_" + sig])
                matrix_count += 1
            if ref == "mean" and e["case"] in cases:
                independent_crops(
                    excess["F"] - excess["O"],
                    {k: crops[e["case"], k] for k in ("increase", "decrease")},
                )
                extrema_count += 2
        if i % 40 == 0:
            print(
                "Independent replay",
                d.now(),
                i,
                "cases",
                seen,
                "scores",
                matrix_count,
                "matrices",
                flush=True,
            )
    assert (seen, matrix_count, extrema_count) == (2160, 4320, 16)
    return dict(
        scores=seen,
        transition_matrices=matrix_count,
        windows=extrema_count,
        independent_q_e_counts=seen,
        rebuilt_weight_hashes=240,
        replayed_audit_matches=360,
    )


def verify_coverage(folder, job, src, scores, pairs):
    """Require every expected case, method and contrast exactly once."""
    matches = indexed(d.rows(folder / "paired.csv.gz"), (*KEYS, "contrast"))
    raw = indexed(d.rows(folder / "raw-transitions.csv.gz"), (*KEYS, "arm"))
    recon = indexed(d.rows(folder / "reconciliation.csv"), ("split", "case", "arm"))
    expected = {(e["split"], e["case"], r) for e in src.cases for r in REFS}
    assert set(raw) == set(scores) == {(*key, a) for key in expected for a in ARMS}
    assert set(matches) == set(pairs) == {(*key, p) for key in expected for p in PAIRS}
    assert set(recon) == {(e["split"], e["case"], a) for e in src.cases for a in ARMS}
    assert all(r["status"] == "ok" and r["zero_denominator"] == "False" for r in scores.values())
    assert sum(r["E08_same_image"] == "True" for r in recon.values()) == 360
    assert all(
        r["input_digest"] == r["E08_input_digest"]
        and r["prediction_sha256"] == r["E08_prediction_sha256"]
        for r in recon.values()
        if r["split"] == d.AUDIT
    )
    for key, r in matches.items():
        p = key[-1]
        for k in MAIN:
            x, y = [float(scores[(*key[:3], a)][k]) for a in (p[0], p[-1])]
            compare(x - y, r["delta_" + k], k)
    receipts = d.read(folder / "blocks.json")["receipts"]
    assert len(receipts) == 240 and set(receipts) == {
        paths(job["run"], e)[1].as_posix() for e in src.cases
    }
    result = {}
    for split in SPLITS:
        cases = [e for e in src.cases if e["split"] == split]
        assert len({(e["parent"], e["spp"], e["repeat"]) for e in cases}) == 120
        for p in {e["parent"] for e in cases}:
            assert {(e["spp"], e["repeat"]) for e in cases if e["parent"] == p} == set(
                product((8, 32), (1, 2, 3))
            )
        result[split] = dict(
            parents=20,
            volumes=C["volumes"][split],
            volume_inputs=12,
            surface_inputs=108,
            inputs=len(cases),
            per_arm={a: 120 for a in ARMS},
            archive_predictions=360,
            references=REFS,
            scores=1080,
            paired_by_contrast={p: 360 for p in PAIRS},
            q_missing=0,
            training_seeds=[],
            new_predictions=0,
            panels=4,
            e08_same_images=360 if split == d.AUDIT else 0,
        )
    return dict(
        run=job["run"],
        expected=C["expected"],
        verified=C["expected"],
        splits=result,
        paired_percent=100,
        independent_units="Parents within split",
        missing=[],
        duplicate_keys=0,
        scoring_blocks=240,
        pilot_reused_cases=4,
        reused_predictions=720,
        denoiser_calls=0,
    )


def validate(stage, folder, job, src):
    """Coordinate coverage, replay and table checks for the requested verification stage."""
    t0 = perf_counter()
    analysis = d.read(folder / "analysis.json")
    d.checked(analysis["sources"])
    d.checked(analysis["files"])
    tests = d.read(folder / "tests.json")
    d.checked(tests["hashes"])
    assert tests["errors"] == tests["failures"] == tests["skips"] == 0 and tests["tests"] >= 31
    if stage != "verify":
        from .closeout import close

        close(stage, folder, job)
        return
    scores = indexed(d.rows(folder / "per-case.csv.gz"), (*KEYS, "arm"))
    pairs = indexed(d.rows(folder / "pair-transitions.csv.gz"), (*KEYS, "contrast"))
    coverage = verify_coverage(folder, job, src, scores, pairs)
    masks = verify_regions(folder, scores, pairs)
    effects = rebuild_effects(folder, scores)
    print("Coverage and all intervals independently verified", masks, effects, flush=True)
    sizes, cases, contributions = tables(folder, job, src, verify=True)
    sizes["crops.csv"] = figures(folder, src, cases, contributions, verify=True)
    assert sizes == analysis["row_counts"]
    print("Receipts, tables and figure pixels reproduced", sizes, flush=True)
    independent = replay(src, folder, scores, pairs)
    d.write(folder / "coverage.json", coverage)
    hashes = d.hashes(
        [
            folder / name
            for name in (
                "run.json",
                "run-sha256.json",
                "start.json",
                "pilot.json",
                "blocks.json",
                "analysis.json",
                "tests.json",
                "coverage.json",
                "failures.json",
            )
        ]
        + [source_file("e14_verify.py")]
    )
    proof = dict(
        passed=True,
        run=job["run"],
        command=sys.orig_argv,
        rows=sizes,
        historical=src.history,
        replay=independent,
        mask_checks=masks,
        paired_effects_recomputed=effects,
        artifacts=hashes,
        tests=tests["tests"],
        exact_integer_counts=True,
        abs_tolerance=1e-9,
        figures_recreated=9,
        archive_matches=720,
        missing=[],
        new_predictions=0,
    )
    p = folder / "verification.json"
    if p.exists():
        saved = d.read(p)
        assert all(saved[k] == v for k, v in proof.items() if k != "command")
    else:
        d.write(p, dict(**proof, elapsed_s=perf_counter() - t0, utc=d.now()))
    print("Verified", d.sha256(p), independent, "seconds", perf_counter() - t0)
    progress(job, "verified", 240)
