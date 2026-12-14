"""Build complete-case E04 tables, including both direct comparators and all budgets."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file

from .run import paths
from .score import score
from .select import balance, grouped, write_csv

ERROR = ("q", "rgb_rmse", "dim_rmse", "highlight_rmse", "dim_gradient_rmse")
QUALITY = (
    *ERROR,
    "raw_rgb_rmse",
    "luminance_rmse",
    "bias",
    "dim_bias",
    "dim_low_variance_bias",
    "dim_low_variance_rmse",
    "highlight_bias",
    "highlight_mae",
)
COUNTS = (
    "bright_outliers",
    "surviving",
    "new_positive",
    "negative_outliers",
    "new_negative",
    "overshoot",
    "eligible_highlights",
    "lost_highlights",
)
TIME = (
    "total_s",
    "statistics_s",
    "variance_s",
    "pooling_s",
    "pooled_scale_s",
    "conditioning_s",
    "preprocessing_s",
    "penalty_s",
    "inference_s",
    "denoiser_s",
    "setup_s",
)
DIRECT = ("oidn-direct", "spatial-direct")


def scopes(rows):
    """Yield the overall evaluation and its reporting subgroups."""
    yield "all", "all", 0, rows
    for (scene,), group in grouped(rows, "parent_scene").items():
        yield "parent", scene, 0, group
    for (n,), group in grouped(rows, "spp").items():
        yield "spp", "all", n, group
    for (scene, n), group in grouped(rows, "parent_scene", "spp").items():
        yield "parent-spp", scene, n, group


def reduce_scores(rows, sel):
    """Combine balanced error summaries and timing records for selected methods."""
    summary, timing = [], []
    for (split, ref, method), group in grouped(rows, "split", "reference", "method").items():
        meta = group[0]
        for scope, parent, n, block in scopes(group):
            if method.endswith("-fixed-8") and not n:
                continue
            rooms = [r for r in block if r["family"] == "rooms"]
            base = dict(
                split=split,
                reference=ref,
                scope=scope,
                parent=parent,
                spp=n,
                method=method,
                model=meta["model"],
                calls=meta["calls"],
                n=len(block),
            )
            choice = sel["choices"][meta["model"]]
            flags = dict(
                winner=method == choice["overall"],
                family_winner=method in choice["family"].values(),
                control=not meta["prep_family"],
                prep_family=meta["prep_family"],
            )
            stats = {key: balance(block, key) for key in QUALITY}
            totals = {key: sum(r[key] for r in block) for key in COUNTS}
            regional = {
                "rooms_" + key: balance(rooms, key)
                for key in ("dim_rmse", "dim_gradient_rmse", "highlight_rmse", "dim_bias")
            }
            summary.append(
                dict(
                    **base,
                    **flags,
                    **stats,
                    **regional,
                    **totals,
                    total_s=balance(block, "total_s"),
                    pooling_s=balance(block, "pooling_s"),
                    rooms_n=len(rooms),
                )
            )
            if ref == "A" and scope in ("all", "spp"):
                times = [r["total_s"] for r in block]
                timing.append(
                    dict(
                        **base,
                        **flags,
                        **stats,
                        **regional,
                        **{k: balance(block, k) for k in TIME},
                        median_s=median(times),
                        p90_s=float(np.quantile(times, 0.90)),
                    )
                )
    for _, block in grouped(timing, "split", "scope", "spp").items():
        for a in block:
            for key in ("q", "rgb_rmse"):
                a["pareto_" + key] = not any(
                    b["total_s"] <= a["total_s"]
                    and b[key] <= a[key]
                    and (b["total_s"] < a["total_s"] or b[key] < a[key])
                    for b in block
                )
            for pool, rule in sel["competitive"].items():
                a["dev_fastest_" + pool] = a["method"] == rule["fastest"]
    return summary, timing


def contrasts(rows, sel):
    """Lock the same contrast definitions for development and legacy."""
    selected = {n for s in sel["choices"].values() for n in s["family"].values()}
    top = {s["overall"] for s in sel["choices"].values()}
    controls = {r["method"] for r in rows if not r["prep_family"]}
    key = set()
    for name in selected:
        own = name.split("-")[0] + "-"
        for other in controls | top:
            if name != other and (
                other in DIRECT
                or other == "raw"
                or other.startswith(own)
                or name in top
                or other in top
                or "pooled-relative" in other
            ):
                key.add((name, other))
        if not name.startswith("alone-"):
            key.add((name, "alone-" + name.split("-", 1)[1]))
    for name in controls - {"raw"}:
        for other in DIRECT:
            if name != other:
                key.add((name, other))
    for name in ("spatial-short-pooled-relative", "spatial-eight-pooled-relative"):
        for other in top | {
            x for x in controls if "scalar" in x or "firefly" in x or "repeat" in x
        }:
            key.add((name, other))
    for prefix in ("oidn", "spatial", "alone"):
        for other in (*DIRECT, prefix + "-fixed-4", "raw"):
            key.add((prefix + "-fixed-8", other))
    for prefix, k in (("oidn", 3), ("spatial", 2)):
        for label, step in (("short", k), ("eight", 8), ("historical", 8)):
            base = prefix + "-" + label + "-"
            key.add((base + "firefly", base + "scalar"))
            for solver in ("scalar", "firefly"):
                key.add((base + solver, prefix + f"-repeat-{step}"))
    key.add(("spatial-short-pooled-relative", "spatial-eight-pooled-relative"))
    key.add(("oidn-short-firefly", "oidn-eight-scalar"))
    return sorted(key)


def direction(delta, tol):
    """Map changes inside the tolerance to a tie."""
    return int(delta > tol) - int(delta < -tol)


def pair_cases(rows, contrasts):
    """Match candidates to controls on observation, split and scoring reference."""
    for (split, ref, case), block in grouped(rows, "split", "reference", "case").items():
        by_name = {r["method"]: r for r in block}
        for candidate, baseline in contrasts:
            # The eight-group diagnostic lacks a paired 8 spp run, so
            # it contributes only at the higher budget.
            if block[0]["spp"] == 8 and candidate.endswith("-fixed-8"):
                continue
            a, b = by_name[candidate], by_name[baseline]
            assert (
                a["input_sha256"] == b["input_sha256"]
                and a["reference_sha256"] == b["reference_sha256"]
            )
            assert a["raw_rgb_rmse"] == b["raw_rgb_rmse"] and not a["zero_raw_error"]
            yield dict(
                split=split,
                reference=ref,
                case=case,
                parent_scene=a["parent_scene"],
                spp=a["spp"],
                repeat=a["repeat"],
                candidate=candidate,
                baseline=baseline,
                **{
                    f"{p}_{key}": r[key]
                    for p, r in (("candidate", a), ("baseline", b))
                    for key in ERROR
                },
                **{
                    "delta_" + k: a[k] - b[k]
                    for k in (
                        *ERROR,
                        "bias",
                        "total_s",
                        "bright_outliers",
                        "new_positive",
                        "new_negative",
                        "lost_highlights",
                    )
                },
            )


def summarize_pairs(pairs, tol):
    """Check expected pair counts before computing aggregate differences."""
    for (split, ref, a, b), block in grouped(
        pairs, "split", "reference", "candidate", "baseline"
    ).items():
        expected = 18 if split == "development" else 12
        assert len(block) == (expected // 2 if a.endswith("-fixed-8") else expected)
        for scope, parent, spp, group in scopes(block):
            if a.endswith("-fixed-8") and not spp:
                continue
            counts = Counter(direction(x["delta_q"], tol) for x in group)
            parents = [balance(g, "delta_q") for g in grouped(group, "parent_scene").values()]
            worst = max(group, key=lambda r: r["delta_q"])
            result = dict(
                split=split,
                reference=ref,
                candidate=a,
                baseline=b,
                scope=scope,
                parent=parent,
                spp=spp,
                n=len(group),
                wins=counts[-1],
                ties=counts[0],
                losses=counts[1],
                min_parent_delta_q=min(parents),
                max_parent_delta_q=max(parents),
                max_delta_q=worst["delta_q"],
                worst_case=worst["case"],
                delta_s=balance(group, "delta_total_s"),
            )
            for key in ERROR:
                x, y = (balance(group, p + "_" + key) for p in ("candidate", "baseline"))
                result.update(
                    {
                        f"candidate_{key}": x,
                        f"baseline_{key}": y,
                        f"delta_{key}": x - y,
                        f"gain_pct_{key}": 100 * (1 - x / y) if y else None,
                    }
                )
            yield result


def sensitivity(gains, tol):
    """Check whether switching between reference A, B and their mean reverses a gain."""
    for keys, g in grouped(
        gains, "split", "candidate", "baseline", "scope", "parent", "spp"
    ).items():
        assert sorted(r["reference"] for r in g) == ["A", "B", "mean-AB"]
        row = dict(zip(("split", "candidate", "baseline", "scope", "parent", "spp"), keys))
        for k in ERROR:
            signs = set()
            for r in g:
                v = r["delta_" + k]
                row[r["reference"] + "_delta_" + k] = v
                signs.add(direction(v, tol if k == "q" else 1e-12))
            row["direction_changed_" + k] = len(signs) > 1
            row["sign_flip_" + k] = {-1, 1} <= signs
        yield row


def report_run(run):
    """Build the comparison tables and fingerprint the completed exports."""
    artifact, report = paths(run)
    plan, sel = (read_json(report / name) for name in ("run.json", "selection.json"))
    rows, checks = score(plan, artifact, report)
    summary, times = reduce_scores(rows, sel)
    windows = [r for r in summary if r["scope"] in ("all", "spp")]
    winners = [r for r in windows if r["family_winner"] or r["control"]]
    for g in grouped(winners, "split", "reference", "scope", "spp").values():
        assert set(DIRECT) <= {r["method"] for r in g} and len(g) == 47
    contrast = contrasts(rows, sel)
    pairs = list(pair_cases(rows, contrast))
    assert len(pairs) == len(
        {(r["case"], r["reference"], r["candidate"], r["baseline"]) for r in pairs}
    )
    tol = plan["config"]["paired_tie_atol"]
    gains = list(summarize_pairs(pairs, tol))
    changes = list(sensitivity(gains, tol))
    for file, data in (
        ("summary", summary),
        ("winners", winners),
        ("parameter-sweep", windows),
        ("timing", times),
        ("paired", pairs),
        ("gains", gains),
        ("reference-sensitivity", changes),
    ):
        write_csv(report / (file + ".csv"), data)
    checks.update(
        run_sha256=sha256(report / "run.json"),
        lock_sha256=sha256(report / "lock.json"),
        selection_sha256=sha256(report / "selection.json"),
        contrasts=len(contrast),
        pairs=len(pairs),
        aggregate_contrasts=len(gains),
        reference_checks=len(changes),
        score_hashes={
            p.name: sha256(p)
            for p in sorted(report.glob("*.csv"))
            if p.stem
            in (
                "per-case",
                "traces",
                "historical-parity",
                "coverage",
                "summary",
                "winners",
                "parameter-sweep",
                "timing",
                "paired",
                "gains",
                "reference-sensitivity",
            )
        },
        source={name: sha256(source_file(name)) for name in ("e04_score.py", "e04_report.py")},
    )
    write_json(report / "analysis.json", checks)
    print(
        "Scores",
        len(rows),
        "contrasts",
        len(contrast),
        "pairs",
        len(pairs),
        "historical",
        checks["historical_rows"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    if not __debug__:
        parser.error("Assertions are required")
    report_run(parser.parse_args().run_id)
