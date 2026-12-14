"""Audit saved E01 predictions and export paired tables and figures."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.reporting import stable_display

from .run import (
    REFERENCES,
    ROWS,
    SOLVERS,
    case_inventory,
    load_saved,
    matrix,
    output_paths,
)


def read_csv(path):
    """Read a historical score table with its original column labels."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    """Write the supplied schema or the union of fields in first-seen order."""
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    pending = path.with_suffix(".csv.pending")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def linear_rmse(image, reference):
    """Measure absolute RGB error in linear radiance units."""
    difference = image.astype(np.float64) - reference
    return float(np.sqrt(np.mean(difference**2)))


def read_arrays(path):
    """Load named arrays before closing the prediction archive."""
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def exact_bytes(first, second):
    """Require identical shape, dtype and pixel bytes for an exact replay."""
    return (
        first.shape == second.shape
        and first.dtype == second.dtype
        and first.tobytes() == second.tobytes()
    )


def archive_audit(case, entry, refs, images, results, manifest, historical):
    """Reconcile new predictions with corresponding historical images and scores."""
    split = entry["split"]
    primary = "evaluation" if split == "legacy" else "development-evaluation"
    full_frame = manifest["config"]["full_frame"]
    archived = []
    expected = {}
    for updates in (1000, 2000):
        folder = Path(full_frame[str(updates)]).parent / primary / "comparison" / case.key
        path = folder / "images.npz"
        values = read_arrays(path)
        for arm in ("uniform", "spatial"):
            method = f"{updates // 1000}k-{arm}-{arm}-firefly"
            original = historical[split][case.key, arm]
            expected[method] = (
                values[f"tuned-{arm}"],
                {"A": float(original[f"step_{updates}_rgb_rmse"])},
            )
            if updates == 1000:
                expected[f"frozen-{arm}-firefly"] = (
                    values[f"frozen-{arm}"],
                    {"A": float(original["frozen_rgb_rmse"])},
                )
        archived.append(
            {
                "case": case.key,
                "split": split,
                "archive": str(path),
                "archive_sha256": sha256(path),
                "raw_byte_exact": exact_bytes(values["raw"], images["raw"]),
                "ffdnet_weight_byte_exact": exact_bytes(values["weight"], images["ffdnet-weight"]),
            }
        )

    folder = Path("artifacts/held-out" if split == "legacy" else "artifacts/denoiser-comparison")
    path = folder / "comparison" / case.key / "images.npz"
    values = read_arrays(path)
    scores = read_json(path.with_name("metrics.json"))
    if scores["input_sha256"] != entry["input_sha256"]:
        raise ValueError(f"Archived control uses a different observation: {case.key}")
    archived.append(
        {
            "case": case.key,
            "split": split,
            "archive": str(path),
            "archive_sha256": sha256(path),
            "raw_byte_exact": exact_bytes(values["raw"], images["raw"]),
            "ffdnet_weight_byte_exact": exact_bytes(
                values["weight-firefly"], images["ffdnet-weight"]
            ),
        }
    )
    controls = {
        "raw": "raw",
        "ffdnet-one-pass": "frozen-uniform-single",
        "ffdnet-scalar": "frozen-uniform-scalar",
        "ffdnet-firefly": "frozen-uniform-firefly",
        "ffdnet-spatial": "frozen-spatial-firefly",
        "oidn-one-pass": "oidn-guides-single",
        "oidn-scalar": "oidn-guides-scalar",
        "oidn-firefly": "oidn-guides-firefly",
    }
    checks = []

    def audit(source, method, archived_image, archived_scores):
        """Compare a shared method against each available archived reference score."""
        if method not in images:
            return
        for reference, score in archived_scores.items():
            archived_rmse = linear_rmse(archived_image, refs[reference])
            fresh = results[method]["metrics"][reference]["rgb_rmse"]
            saved_delta, fresh_delta = archived_rmse - score, fresh - score
            checks.append(
                {
                    "case": case.key,
                    "split": split,
                    "source": source,
                    "method": method,
                    "reference": reference,
                    "saved_rmse": score,
                    "archived_image_rmse": archived_rmse,
                    "fresh_rmse": fresh,
                    "archived_minus_saved": saved_delta,
                    "fresh_minus_saved": fresh_delta,
                    "prediction_max_abs_difference": float(
                        np.max(np.abs(archived_image - images[method]))
                    ),
                    "passed": abs(saved_delta) < 1e-15
                    and abs(fresh_delta) <= manifest["config"]["archive_rmse_atol"],
                }
            )

    for method, (archived_image, metrics) in expected.items():
        audit("full-frame-checkpoint-csv", method, archived_image, metrics)
    for key, method in controls.items():
        archive_scores = {"A": scores["results"][key]["rgb_rmse"]}
        if split == "legacy":
            original = historical["frozen"][case.layout, case.spp, case.repeat, key]
            archive_scores = {
                "A": float(original["rgb_rmse"]),
                "B": float(original["rgb_rmse_ref2"]),
            }
        audit("historical-frozen-controls", method, values[key], archive_scores)
    return archived, checks


def rows_for_case(row, methods, manifest):
    """Expand a case into measurement, trace and replay records."""
    entry = row["case"]
    arrays = read_arrays(Path(row["prediction_path"]))
    saved_results = row["results"]
    refs = {}
    for label, ref in entry["references"].items():
        refs[label] = read_arrays(Path(ref["path"]))["beauty"].astype(np.float64)
    refs["mean-AB"] = (refs["A"] + refs["B"]) / 2
    raw = saved_results["raw"]["metrics"]
    metrics, traces, checks = [], [], []
    for m in methods:
        result = saved_results[m.key]
        identity = {
            key: entry[key]
            for key in (
                "split",
                "case",
                "family",
                "parent_scene",
                "layout",
                "resolution",
                "spp",
                "repeat",
                "input_sha256",
                "render_seconds",
            )
        }
        asset = manifest["assets"].get(m.model, {})
        common = {
            "run": manifest["run_id"],
            "dataset_sha256": manifest["dataset_sha256"],
            **identity,
            "method": m.key,
            "model": m.model,
            "checkpoint_sha256": asset.get("sha256"),
            "training_seed": asset.get("training_seed"),
            "checkpoint_state_key": asset.get("state_key"),
            "training_updates": asset.get("updates"),
            "conditioning": m.conditioning,
            "solver": m.solver,
            "score": m.score,
            "conditioning_score": "firefly" if m.conditioning == "spatial" else None,
            "rho": m.rho,
            "strength": m.strength,
            "sigma_255": m.sigma_255,
            "status": result["status"],
        }
        for trace in result.get("trace", []):
            traces.append({**common, **trace})
        for check in result.get("invariants", []):
            checks.append({**common, **check})
        runtime = {key: value for key, value in result.items() if key.endswith("_seconds")}
        for label, ref in refs.items():
            values = result.get("metrics", {}).get(label, {})
            raw_error = raw[label]["rgb_rmse"]
            if m.key in arrays:
                prediction = arrays[m.key]
                if prediction.shape != ref.shape or prediction.dtype != np.float32:
                    raise ValueError(
                        f"Invalid saved prediction metadata for {entry['case']} {m.key}"
                    )
                recomputed = linear_rmse(prediction, ref)
                if not np.isfinite(recomputed) or recomputed != values["rgb_rmse"]:
                    raise ValueError(
                        f"Independent RGB RMSE check failed for {entry['case']} {m.key} {label}"
                    )
            metrics.append(
                {
                    **common,
                    "step": m.step,
                    "reference": label,
                    "reference_sha256": entry["references"].get(label, {}).get("sha256"),
                    "raw_rgb_rmse": raw_error,
                    "zero_raw_error": raw_error == 0,
                    "q": values["rgb_rmse"] / raw_error if values and raw_error else None,
                    **values,
                    "forward_calls": result.get("forward_calls"),
                    **runtime,
                    "prediction_path": row["prediction_path"] if values else None,
                    "prediction_sha256": row["prediction_sha256"] if values else None,
                    "prediction_key": m.key if values else None,
                    "error": result.get("error"),
                }
            )
    return metrics, traces, checks, arrays, refs


def matched_contrasts():
    """Define comparisons that isolate checkpoint, conditioning or solver choice."""
    contrasts = []
    for model, condition in (*ROWS, ("oidn", "guides")):
        key = f"{model}-{condition}"
        contrasts += [(f"{key}-firefly", f"{key}-{base}") for base in ("single", "scalar")]
    for solver in SOLVERS:
        for checkpoint in ("frozen", "1k", "2k"):
            spatial, uniform = (
                ("frozen-spatial", "frozen-uniform")
                if checkpoint == "frozen"
                else (
                    f"{checkpoint}-spatial-spatial",
                    f"{checkpoint}-uniform-uniform",
                )
            )
            contrasts.append((f"{spatial}-{solver}", f"{uniform}-{solver}"))
            if checkpoint != "frozen":
                for arm, key in (("spatial", spatial), ("uniform", uniform)):
                    contrasts += [
                        (f"{key}-{solver}", b)
                        for b in (
                            f"frozen-{arm}-{solver}",
                            "oidn-guides-single",
                        )
                    ]
        for arm in ("uniform", "spatial"):
            other = "spatial" if arm == "uniform" else "uniform"
            contrasts.append((f"1k-{arm}-{other}-{solver}", f"1k-{arm}-{arm}-{solver}"))
    return contrasts


def average(rows, field):
    """Reduce matched repeats inside scene/spp, then spp, then scenes."""
    cells = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            cells[row["parent_scene"], row["spp"]].append(row[field])
    scenes = defaultdict(list)
    for (scene, _), items in cells.items():
        scenes[scene].append(mean(items))
    return mean(mean(items) for items in scenes.values()) if scenes else None


def scopes(entry):
    """Identify the reporting groups containing this observation."""
    return (
        ("all", "all"),
        ("spp", str(entry["spp"])),
        ("family", entry["family"]),
        ("layout-spp", f"{entry['layout']}/{entry['spp']}"),
    )


def summarize(rows, manifest, tie):
    """Reduce successful scores and pair methods within each eligible group."""
    successful = [row for row in rows if row["status"] == "ok"]
    indexed = {(r["case"], r["method"], r["reference"]): r for r in successful}
    if len(indexed) != len(successful):
        raise ValueError("Duplicate case/method/reference key")
    by_scope = defaultdict(list)
    for entry in manifest["cases"]:
        for scope in scopes(entry):
            by_scope[entry["split"], *scope].append(entry)
    summaries, paired, gains = [], [], []
    contrasts = matched_contrasts()
    for split, scope_type, scope_value in by_scope:
        entries = by_scope[split, scope_type, scope_value]
        for ref in REFERENCES:
            group = {
                "split": split,
                "group": scope_type,
                "group_value": scope_value,
                "reference": ref,
            }
            for method in (m["method"] for m in manifest["methods"]):
                values = [
                    indexed[entry["case"], method, ref]
                    for entry in entries
                    if (entry["case"], method, ref) in indexed
                ]
                summaries.append(
                    {
                        **group,
                        "method": method,
                        "expected": len(entries),
                        "n": len(values),
                        "n_q": sum(row["q"] is not None for row in values),
                        "n_parents": len({row["parent_scene"] for row in values}),
                        "mean_q": average(values, "q"),
                        "mean_rgb_rmse": average(values, "rgb_rmse"),
                        "mean_inference_seconds": average(values, "inference_wall_seconds"),
                    }
                )
            for candidate, baseline in contrasts:
                values = []
                for entry in entries:
                    a = indexed.get((entry["case"], candidate, ref))
                    b = indexed.get((entry["case"], baseline, ref))
                    # Skip the entire pair if either side is absent. Subtracting independent method
                    # means could otherwise compare different sets of scenes.
                    if a is None or b is None:
                        continue
                    delta_q = a["q"] - b["q"] if a["q"] is not None else None
                    values.append(
                        {
                            "split": split,
                            "reference": ref,
                            "candidate": candidate,
                            "baseline": baseline,
                            **{
                                key: entry[key]
                                for key in (
                                    "case",
                                    "layout",
                                    "family",
                                    "parent_scene",
                                    "spp",
                                    "repeat",
                                )
                            },
                            "candidate_q": a["q"],
                            "baseline_q": b["q"],
                            "delta_q": delta_q,
                            "candidate_rgb_rmse": a["rgb_rmse"],
                            "baseline_rgb_rmse": b["rgb_rmse"],
                            "delta_rgb_rmse": a["rgb_rmse"] - b["rgb_rmse"],
                            "relative_outcome": None
                            if delta_q is None
                            else direction(delta_q, tie),
                        }
                    )
                if scope_type == "all":
                    paired.extend(values)
                metrics = {}
                for label in ("q", "rgb_rmse"):
                    a, b = (
                        average(values, f"candidate_{label}"),
                        average(values, f"baseline_{label}"),
                    )
                    metrics.update(
                        {
                            f"candidate_mean_{label}": a,
                            f"baseline_mean_{label}": b,
                            f"delta_{label}": average(values, f"delta_{label}"),
                            f"gain_pct_{label}": 100 * (1 - a / b) if b else None,
                        }
                    )
                gains.append(
                    {
                        **group,
                        "candidate": candidate,
                        "baseline": baseline,
                        "expected": len(entries),
                        "n": len(values),
                        "n_q": sum(r["delta_q"] is not None for r in values),
                        "n_parents": len({r["parent_scene"] for r in values}),
                        "wins": sum(r["relative_outcome"] == "win" for r in values),
                        "ties": sum(r["relative_outcome"] == "tie" for r in values),
                        "losses": sum(r["relative_outcome"] == "loss" for r in values),
                        "worst_delta_q": max(
                            (r["delta_q"] for r in values if r["delta_q"] is not None), default=None
                        ),
                        **metrics,
                    }
                )
    return summaries, paired, gains


def direction(delta, tie):
    """Use the stated tolerance to distinguish ties from directional changes."""
    if abs(delta) <= tie:
        return "tie"
    return "win" if delta < 0 else "loss"


def sensitivity(gains, tie):
    """Find gains that change direction when the target reference changes."""
    grouped = defaultdict(dict)
    for row in gains:
        key = tuple(row[k] for k in ("split", "group", "group_value", "candidate", "baseline"))
        grouped[key][row["reference"]] = row
    flags = []
    for key, refs in grouped.items():
        for metric, tolerance in (("q", tie), ("rgb_rmse", 1e-12)):
            deltas = {label: refs[label][f"delta_{metric}"] for label in REFERENCES}
            if any(value is None for value in deltas.values()):
                continue
            signs = {label: direction(value, tolerance) for label, value in deltas.items()}
            if len(set(signs.values())) > 1:
                flags.append(
                    {
                        **dict(
                            zip(("split", "group", "group_value", "candidate", "baseline"), key)
                        ),
                        "metric": metric,
                        **{f"delta_{label}": value for label, value in deltas.items()},
                        **{f"outcome_{label}": value for label, value in signs.items()},
                        "sign_reversal": {"win", "loss"} <= set(signs.values()),
                    }
                )
    return flags


def save_figure(fig, path):
    """Publish a completed PNG from a temporary file."""
    pending = path.with_suffix(".pending.png")
    fig.savefig(pending, dpi=150, bbox_inches="tight", facecolor="white")
    pending.replace(path)
    plt.close(fig)


def figures(report, paired, example_data):
    """Plot paired outcomes and corresponding archived examples."""
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    chart, axes = plt.subplots(2, 2, figsize=(8.2, 7.6), layout="constrained")
    styles = {"cornell": "#596578", "glossy": "#007c83", "rooms": "#be5633"}
    for ax, (split, arm) in zip(
        axes.flat,
        (
            ("development", "uniform"),
            ("development", "spatial"),
            ("legacy", "uniform"),
            ("legacy", "spatial"),
        ),
        strict=True,
    ):
        model = f"1k-{arm}-{arm}"
        relevant = [
            r
            for r in paired
            if r["split"] == split
            and r["reference"] == "A"
            and r["candidate"] == model + "-firefly"
            and r["baseline"] == model + "-single"
            and r["delta_q"] is not None
        ]
        maximum = max((max(row["baseline_q"], row["candidate_q"]) for row in relevant), default=1.0)
        limit = max(0.05, 1.1 * maximum)
        ax.plot((0, limit), (0, limit), color=".65", lw=1, ls="--", zorder=0)
        for family, color in styles.items():
            for spp, marker in ((8, "o"), (32, "s")):
                group = [r for r in relevant if r["family"] == family and r["spp"] == spp]
                if group:
                    ax.scatter(
                        [r["baseline_q"] for r in group],
                        [r["candidate_q"] for r in group],
                        marker=marker,
                        color=color,
                        s=28,
                        label=f"{family}, {spp} spp",
                    )
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            aspect="equal",
            title=f"{split.title()} · 1k {arm}",
            xlabel="One-pass relative RMSE",
            ylabel="Firefly relative RMSE",
        )
        if relevant:
            ax.legend(fontsize=7, loc="upper left", frameon=False)
    chart.suptitle("Fixed trained checkpoint and conditioning · Reference A")
    path = folder / "paired-1k.png"
    save_figure(chart, path)
    figures_saved = [{"figure": str(path), "reference": "A", "data": "paired.csv"}]
    for entry, images, ref in example_data:
        chart, axes = plt.subplots(2, 4, figsize=(10.4, 5.5), layout="constrained")
        single, firefly = "1k-spatial-spatial-single", "1k-spatial-spatial-firefly"
        if single not in images or firefly not in images or "oidn-guides-single" not in images:
            plt.close(chart)
            continue
        rgb = [
            ("Raw input", images["raw"]),
            ("Reference A", ref),
            ("FFDNet 1k once", images[single]),
            ("FFDNet 1k firefly", images[firefly]),
            ("OIDN once", images["oidn-guides-single"]),
        ]
        for ax, (title, image) in zip(axes.flat, rgb):
            ax.imshow(stable_display(image, 0.4))
            ax.set_title(title, fontsize=10)
        for ax, (title, key, low, high) in zip(
            list(axes.flat)[5:],
            (
                ("Firefly score", "firefly-score", 0.0, 1.0),
                ("FFDNet penalty", "ffdnet-weight", 0.1, 1.9),
                (
                    "FFDNet spatial sigma × 255",
                    "spatial-sigma",
                    15 * np.sqrt(0.1),
                    15 * np.sqrt(1.9),
                ),
            ),
            strict=True,
        ):
            value = images[key] * 255 if key == "spatial-sigma" else images[key]
            panel = ax.imshow(value, cmap="viridis", vmin=low, vmax=high)
            chart.colorbar(panel, ax=ax, orientation="horizontal", shrink=0.86, pad=0.025)
            ax.set_title(title, fontsize=10)
        for ax in axes.flat:
            ax.set_axis_off()
        chart.suptitle(f"{entry['split'].title()} · {entry['case']}")
        path = folder / f"example-{entry['case'].replace('/', '-')}.png"
        save_figure(chart, path)
        figures_saved.append(
            {
                "figure": str(path),
                "case": entry["case"],
                "reference": "A",
                "shared_display_asinh_white": 0.4,
                "asset": entry["input_path"],
            }
        )
    return figures_saved


def compare_replay(artifact, manifest, methods, replay_id):
    """Check an independent run against the original manifest and saved predictions."""
    replay, replay_report = output_paths(replay_id)
    other = read_json(replay_report / "run.json")
    excluded = {"run_id", "command", "created_utc"}
    if {k: v for k, v in other.items() if k not in excluded} != {
        k: v for k, v in manifest.items() if k not in excluded
    }:
        raise ValueError("Replay provenance differs")
    checks = []
    for entry in manifest["cases"]:
        if entry["case"] not in manifest["config"]["smoke_cases"]:
            continue
        first, second = (load_saved(path, entry, methods) for path in (artifact, replay))
        a, b = (read_arrays(Path(row["prediction_path"])) for row in (first, second))
        exact = a.keys() == b.keys() and all(exact_bytes(a[key], b[key]) for key in a)
        quality = all(
            first["results"][m.key]["metrics"] == second["results"][m.key]["metrics"]
            for m in methods
        )
        traces = all(
            first["results"][m.key]["trace"] == second["results"][m.key]["trace"] for m in methods
        )
        checks.append(
            {
                "case": entry["case"],
                "array_count": len(a),
                "array_bytes_equal": exact,
                "score_rows_equal": quality,
                "traces_equal": traces,
                "passed": exact and quality and traces,
            }
        )
    return checks


def main():
    """Audit the pilot matrix and write its measurement tables, figures and checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--compare-smoke", help="An independently run smoke ID to verify against resumed results"
    )
    args = parser.parse_args()
    artifact, report = output_paths(args.run_id)
    manifest_path = report / "run.json"
    manifest = read_json(manifest_path)
    methods = matrix(manifest["settings"])
    observed = list(case_inventory(Path(manifest["config"]["legacy_root"])))
    if manifest["cases"] != [entry for _, entry in observed]:
        raise ValueError("Case inventory no longer matches inference")
    historical = {}
    for split, suffix in (("development", "development"), ("legacy", "heldout")):
        historical[split] = {
            (r["case"], r["arm"]): r
            for r in read_csv(Path(f"report/results/full-frame-{suffix}-checkpoints.csv"))
        }
    historical["frozen"] = {
        (r["layout"], int(r["spp"]), int(r["repeat"]), r["method"]): r
        for r in read_csv(Path("report/results/heldout-per-seed.csv"))
    }
    rows, traces, invariants, archive_sets, archived_scores, examples, missing = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    example_cases = {
        *manifest["config"]["smoke_cases"],
        "glossy-held/08spp-r1",
        "rooms-held/32spp-r1",
    }
    case_times = []
    for case, entry in observed:
        saved = load_saved(artifact, entry, methods)
        if saved is None:
            missing.extend(
                {
                    "split": entry["split"],
                    "case": case.key,
                    "method": m.key,
                    "status": "unrun",
                    "reason": "No completed case record",
                }
                for m in methods
            )
            continue
        values, trace, check, images, refs = rows_for_case(saved, methods, manifest)
        rows.extend(values)
        traces.extend(trace)
        invariants.extend(check)
        disk, comparisons = archive_audit(
            case, entry, refs, images, saved["results"], manifest, historical
        )
        archive_sets.extend(disk)
        archived_scores.extend(comparisons)
        if case.key in example_cases:
            examples.append((entry, {k: v for k, v in images.items()}, refs["A"]))
        for m in methods:
            result = saved["results"][m.key]
            if result["status"] != "ok":
                missing.append(
                    {
                        "split": entry["split"],
                        "case": case.key,
                        "method": m.key,
                        "status": result["status"],
                        "reason": result.get("error", "Invariant tolerance"),
                    }
                )
            elif m.step != result["forward_calls"]:
                raise ValueError(f"Wrong observed call count for {case.key} {m.key}")
        case_times.append(saved["case_wall_seconds"])
    tie = manifest["config"]["paired_tie_atol"]
    summary, paired, gains = summarize(rows, manifest, tie)
    method_registry = {m["method"]: m for m in manifest["methods"]}
    matrix_table = [{**method_registry[r["method"]], **r} for r in summary if r["group"] == "all"]
    forward_table = []
    for split, expected in manifest["planned_prediction_cells"].items():
        for method in methods:
            observed_calls = [
                r["forward_calls"]
                for r in rows
                if r["split"] == split
                and r["reference"] == "A"
                and r["method"] == method.key
                and r["forward_calls"] is not None
            ]
            forward_table.append(
                {
                    "split": split,
                    "method": method.key,
                    "expected_cases": expected // len(methods),
                    "observed_cases": len(observed_calls),
                    "planned_calls_per_case": method.step,
                    "observed_min_calls": min(observed_calls, default=None),
                    "observed_max_calls": max(observed_calls, default=None),
                    "observed_total_calls": sum(observed_calls),
                    "extra_warmup_calls": len(observed_calls) if method.solver == "single" else 0,
                }
            )
    tables = {
        "per-case": rows,
        "traces": traces,
        "paired": paired,
        "summary": summary,
        "per-group-gains": gains,
        "matrix": matrix_table,
        "forward-counts": forward_table,
        "reference-sensitivity": sensitivity(gains, tie),
        "invariants": invariants,
        "archive-input-checks": archive_sets,
        "archive-score-checks": archived_scores,
        "missing": missing,
    }
    for name, table in tables.items():
        columns = ["split", "case", "method", "status", "reason"] if name == "missing" else None
        write_csv(report / f"{name}.csv", table, columns)
    coverage = {
        split: {
            "expected": count,
            "successful": sum(
                r["split"] == split and r["status"] == "ok" and r["reference"] == "A" for r in rows
            ),
            "missing": sum(r["split"] == split for r in missing),
        }
        for split, count in manifest["planned_prediction_cells"].items()
    }
    for split, counts in coverage.items():
        if counts["successful"] + counts["missing"] != counts["expected"]:
            raise ValueError(f"Coverage disagrees with plan for {split}")
    annotated = sorted(
        (
            r
            for r in summary
            if r["split"] == "development"
            and r["group"] == "all"
            and r["reference"] == "A"
            and r["n_q"] == r["expected"]
            and r["mean_q"] is not None
            and r["method"].startswith(("1k-", "2k-"))
            and any(
                r["method"].startswith(prefix)
                for prefix in (
                    "1k-uniform-uniform-",
                    "1k-spatial-spatial-",
                    "2k-uniform-uniform-",
                    "2k-spatial-spatial-",
                )
            )
        ),
        key=lambda r: r["mean_q"],
    )
    if annotated:
        best = min(
            (row for row in annotated if row["mean_q"] - annotated[0]["mean_q"] <= tie),
            key=lambda row: (
                next(m.step for m in methods if m.key == row["method"]),
                row["mean_inference_seconds"],
                row["method"],
            ),
        )
    else:
        best = None
    write_json(
        report / "selection.json",
        {
            "inference_selection": None,
            "all_arms_fixed": True,
            "development_best_matching_trained_for_oidn_comparison": best,
            "pool": "Matched 1k and 2k arms under each prescribed solver, ranked on development A only",
        },
    )
    figure_list = figures(report, paired, examples)
    write_json(report / "figures.json", figure_list)
    replay = (
        compare_replay(artifact, manifest, methods, args.compare_smoke)
        if args.compare_smoke
        else []
    )
    verification = {
        "run_manifest_sha256": sha256(manifest_path),
        "analysis_source_sha256": sha256(Path(__file__)),
        "analysis_command": f"python -m admmdenoising.studies.pilot_checkpoints.report {' '.join(sys.argv[1:])}",
        "matplotlib_version": matplotlib.__version__,
        "coverage": coverage,
        "scoring_rows": len(rows),
        "independently_recomputed_rmse": sum("rgb_rmse" in row for row in rows),
        "zero_raw_error_rows": sum(row["zero_raw_error"] for row in rows),
        "forward_calls": sum((r["forward_calls"] or 0) for r in rows if r["reference"] == "A"),
        "warmup_calls": sum(
            "shared_warmup_seconds" in r and r["solver"] == "single"
            for r in rows
            if r["reference"] == "A"
        ),
        "traces": len(traces),
        "invariants": len(invariants),
        "invariant_max_abs": {
            name: max(r["max_abs"] for r in invariants if r["check"] == name)
            for name in {r["check"] for r in invariants}
        },
        "archive_bundles": len(archive_sets),
        "archive_score_checks": len(archived_scores),
        "archive_expected_score_checks": sum(
            22 if entry["split"] == "legacy" else 14 for entry in manifest["cases"]
        ),
        "archive_max_fresh_rmse_difference": max(
            (abs(r["fresh_minus_saved"]) for r in archived_scores), default=None
        ),
        "archive_max_saved_rmse_difference": max(
            (abs(r["archived_minus_saved"]) for r in archived_scores), default=None
        ),
        "archive_failed_score_checks": sum(not r["passed"] for r in archived_scores),
        "archive_byte_failures": sum(
            not (r["raw_byte_exact"] and r["ffdnet_weight_byte_exact"]) for r in archive_sets
        ),
        "resume_vs_clean_smoke_id": args.compare_smoke,
        "resume_vs_clean_smoke": replay,
        "case_wall_seconds_sum": sum(case_times),
        "table_sha256": {name: sha256(report / f"{name}.csv") for name in tables},
        "figure_sha256": {
            record["figure"]: sha256(Path(record["figure"])) for record in figure_list
        },
    }
    write_json(report / "verification.json", verification)
    print(f"{coverage}; {len(rows)} scoring rows; {len(traces)} trace rows", flush=True)
    if (
        missing
        or verification["archive_failed_score_checks"]
        or verification["archive_byte_failures"]
        or verification["archive_expected_score_checks"] != len(archived_scores)
        or not all(r["passed"] for r in replay)
    ):
        raise SystemExit(
            "E01 results were saved with missing cells or failed checks. See verification.json."
        )


if __name__ == "__main__":
    main()
