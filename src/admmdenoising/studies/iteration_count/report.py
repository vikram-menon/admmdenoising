"""Audit E02 records, summarize matched effects and plot iteration curves."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.studies.pilot_checkpoints.report import (
    average,
    direction,
    exact_bytes,
    linear_rmse,
    read_arrays,
    read_csv,
    save_figure,
    scopes,
    write_csv,
)
from admmdenoising.studies.pilot_checkpoints.run import REFERENCES, compare_arrays

from .run import CONDITIONING, Trajectory, paths
from .select import collect

STAGES = ("grid", "boundary", "strength", "final-dev", "legacy")
SCORE_FIELDS = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "highlight_rmse",
    "dim_bias",
    "highlight_bias",
    "bright_outliers",
)


def case_fields(run, entry):
    """Copy case and scene identifiers into each evaluation record."""
    keys = (
        "split",
        "case",
        "layout",
        "family",
        "parent_scene",
        "resolution",
        "spp",
        "repeat",
        "input_sha256",
    )
    return {
        "run": run["run_id"],
        "dataset_sha256": run["dataset_sha256"],
        **{key: entry[key] for key in keys},
    }


def reference_images(entry):
    """Load both independent references and form their pixelwise mean."""
    images = []
    for name in ("A", "B"):
        with np.load(entry["references"][name]["path"], allow_pickle=False) as bundle:
            images.append(bundle["beauty"].astype(np.float64))
    a, b = images
    return dict(zip(REFERENCES, (a, b, (a + b) / 2)))


def reference_fields(entry, ref):
    """Identify which reference files contributed to this score."""
    return {
        "reference": ref,
        "reference_sha256": (
            entry["references"][ref]["sha256"]
            if ref != "mean-AB"
            else "+".join(entry["references"][key]["sha256"] for key in ("A", "B"))
        ),
    }


def audit_smoke(artifact, report, run):
    """Compare the initial smoke test with its separately saved replay."""
    first = list(collect(artifact, report, run, "smoke"))
    second = list(collect(artifact, report, run, "smoke-replay"))
    n_images = 0
    checks = []
    for (entry, a_path, requests, a), (_, b_path, _, b) in zip(first, second, strict=True):
        if not a or not b:
            raise ValueError("Complete the primary smoke and independent replay before auditing")
        arrays, replay = (read_arrays(folder / "images.npz") for folder in (a_path, b_path))
        if arrays.keys() != replay.keys() or not all(
            exact_bytes(image, replay[key]) for key, image in arrays.items()
        ):
            raise ValueError(f"Independent smoke image mismatch: {a_path}")
        n_images += len(arrays)
        for request in requests:
            job = Trajectory(**request["trajectory"])
            for step in request["steps"]:
                a_metrics = a["results"][job.key]["scores"][str(step)]["metrics"]
                b_metrics = b["results"][job.key]["scores"][str(step)]["metrics"]
                if a_metrics != b_metrics:
                    raise ValueError(
                        f"Independent smoke score mismatch on {entry['case']}, {job.key}, K={step}"
                    )
        checks.extend(a["checks"])
    if not all(c["passed"] for c in checks):
        raise ValueError("A smoke invariant failed")
    prefix = [c for c in checks if c["kind"] == "prefix"]
    return {
        "exact_replay_images": n_images,
        "invariant_checks": len(checks),
        "prefix_checks": len(prefix),
        "exact_prefix_checks": sum(c["exact"] for c in prefix),
    }


def audit_backend(artifact, report, run, cpu_id):
    """Check matching CPU and accelerator predictions against the parity criteria."""
    cpu, cpu_report = paths(cpu_id)
    verification = audit_smoke(artifact, report, run)
    differences, q_differences, image_differences = [], [], []
    case = run["e02_config"]["smoke_case"]
    for _entry, folder, _requests, record in collect(artifact, report, run, "smoke"):
        original = cpu / "smoke" / case / folder.name
        expected, actual = (read_arrays(path / "images.npz") for path in (original, folder))
        if expected.keys() != actual.keys():
            raise ValueError("CPU and DirectML smoke cells differ")
        image_differences.extend(
            float(np.max(np.abs(expected[key] - actual[key]))) for key in expected
        )
        old = read_json(original / "record.json")
        for method, values in old["results"].items():
            for step, snapshot in values["scores"].items():
                for ref, measured in snapshot["metrics"].items():
                    observed = record["results"][method]["scores"][step]["metrics"][ref]
                    differences.append(abs(measured["rgb_rmse"] - observed["rgb_rmse"]))
                    q_differences.append(abs(measured["q"] - observed["q"]))
    tolerance = run["config"]["archive_rmse_atol"]
    if max(differences) > tolerance:
        raise ValueError(
            "DirectML smoke scoring differs from CPU beyond the historical-control tolerance"
        )
    write_json(
        report / "backend-parity.json",
        {
            **verification,
            "cpu_run_sha256": sha256(cpu_report / "run.json"),
            "location": case,
            "matched_images": len(image_differences),
            "matched_reference_scores": len(differences),
            "max_abs_prediction_difference": max(image_differences),
            "max_abs_rmse_difference": max(differences),
            "max_abs_q_difference": max(q_differences),
            "rmse_atol": tolerance,
            "ffdnet_convolution": "DmlExecutionProvider, CPU fallback disabled",
        },
    )


def read_stage(artifact, report, run, stage, scores, traces, missing, audit):
    """Audit scheduled jobs and collect metrics, traces, missing cases and cost totals."""
    coverage = Counter({"expected": 0, "successful": 0, "failed": 0, "unstarted": 0})
    cost = Counter()
    for entry, folder, requests, record in collect(artifact, report, run, stage):
        case = case_fields(run, entry)
        if record:
            receipt = read_json(folder / "receipt.json")
            images = read_arrays(folder / "images.npz") if receipt["prediction_sha256"] else {}
            refs = reference_images(entry) if images else {}
            raw_metrics = record["raw_metrics"]
            cost.update(record["shared_seconds"])
            for ref, raw in raw_metrics.items():
                key = (case["case"], "raw", 0, ref)
                if key not in scores:
                    e = raw["rgb_rmse"]
                    scores[key] = {
                        **case,
                        "method": "raw",
                        "model": "raw",
                        "solver": "raw",
                        "conditioning": "none",
                        "step": 0,
                        "status": "ok",
                        "stage": stage,
                        "forward_calls": 0,
                        "q": 1.0 if e else None,
                        **reference_fields(entry, ref),
                        **raw,
                        "raw_rgb_rmse": e,
                        "zero_raw_error": not e,
                        "prediction_path": entry["input_path"],
                        "prediction_sha256": entry["input_sha256"],
                        "prediction_key": "beauty",
                    }
            audit["invariants"] += len(record["checks"])
            audit["invariant_failures"] += sum(not row["passed"] for row in record["checks"])
            solvers = {r["trajectory"]["solver"] for r in requests}
            if "single" not in solvers and solvers.intersection(("scalar", "firefly")):
                cost["untraced_invariant_single_calls"] += 1
        for request in requests:
            job = Trajectory(**request["trajectory"])
            info = {
                **case,
                "method": job.key,
                **request["trajectory"],
                "stage": stage,
                "conditioning": CONDITIONING[job.model],
            }
            result = record["results"][job.key] if record else None
            coverage["expected"] += len(request["steps"])
            if not result or result["status"] != "ok":
                status = "failed" if result else "unstarted"
                coverage[status] += len(request["steps"])
                for step in request["steps"]:
                    missing.append(
                        {
                            **info,
                            "step": step,
                            "status": status,
                            "error": result["error"] if result else None,
                        }
                    )
                continue
            cost["trajectories"] += 1
            cost["trajectory_wall_seconds"] += result["trajectory_wall_seconds"]
            cost["penalty_seconds"] += result["penalty_seconds"]
            for trace in result["trace"]:
                cost["forward_calls"] += 1
                cost["denoiser_seconds"] += trace["denoiser_seconds"]
                traces.append({**info, **trace})
            for step in request["steps"]:
                snapshot = result["scores"][str(step)]
                asset = run["assets"][job.model]
                prediction_key = f"{job.key}-k{step}"
                has_image = prediction_key in images
                if has_image:
                    image = images[prediction_key]
                    if (
                        image.shape != (entry["resolution"], entry["resolution"], 3)
                        or image.dtype != np.float32
                    ):
                        raise ValueError(
                            f"Wrong stored image shape or dtype for {entry['case']}, {prediction_key}"
                        )
                elif step in request["save_steps"]:
                    raise ValueError(f"Missing finalist {entry['case']}, {prediction_key}")
                coverage["successful"] += 1
                for ref, measured in snapshot["metrics"].items():
                    key = (case["case"], job.key, step, ref)
                    raw_rmse = raw_metrics[ref]["rgb_rmse"]
                    row = {
                        **info,
                        **reference_fields(entry, ref),
                        **measured,
                        "status": "ok",
                        "step": step,
                        "checkpoint_sha256": asset["sha256"],
                        "checkpoint_state_key": asset.get("state_key"),
                        "training_seed": asset.get("training_seed"),
                        "training_updates": asset.get("updates"),
                        "score": "firefly" if job.alpha else None,
                        "conditioning_alpha": 0.9 if CONDITIONING[job.model] == "spatial" else None,
                        "raw_rgb_rmse": raw_rmse,
                        "zero_raw_error": not raw_rmse,
                        "forward_calls": step,
                        "denoiser_seconds": snapshot["denoiser_seconds"],
                        "trajectory_wall_seconds": result["trajectory_wall_seconds"],
                        "executed_trajectory_steps": len(result["trace"]),
                        "penalty_seconds": result["penalty_seconds"],
                        **record["shared_seconds"],
                        "prediction_path": str(folder / "images.npz") if has_image else None,
                        "prediction_sha256": receipt["prediction_sha256"] if has_image else None,
                        "prediction_key": prediction_key if has_image else None,
                    }
                    if has_image:
                        error = linear_rmse(image, refs[ref])
                        if abs(error - row["rgb_rmse"]) > 1e-15:
                            raise ValueError(f"Stored metric mismatch: {key}")
                        audit["fresh_rmse_checks"] += 1
                    if key in scores:
                        audit["development_replay_scores"] += 1
                        if any(scores[key][field] != measured[field] for field in measured):
                            raise ValueError(f"Development finalist score drift: {key}")
                        if has_image:
                            for field in ("prediction_path", "prediction_sha256", "prediction_key"):
                                scores[key][field] = row[field]
                    else:
                        scores[key] = row
    return dict(coverage), dict(cost)


def check_historical(run, scores):
    """Compare overlapping observations with the earlier checkpoint study."""
    old = read_csv(Path(run["e02_config"]["e01_report"]) / "per-case.csv")
    count, max_difference = 0, 0.0
    for row in old:
        model, solver = row["model"], row["solver"]
        if model != "raw" and CONDITIONING.get(model) != row["conditioning"]:
            continue
        if model == "raw":
            key = (row["case"], "raw", 0, row["reference"])
        else:
            job = Trajectory(
                model,
                int(row["sigma_255"]) if row["sigma_255"] else None,
                solver,
                float(row["rho"]) if row["rho"] else None,
                0.9 if solver == "firefly" else 0.0 if solver == "scalar" else None,
            )
            key = (row["case"], job.key, int(row["step"]), row["reference"])
        value = scores.get(key)
        if value:
            delta = abs(value["rgb_rmse"] - float(row["rgb_rmse"]))
            max_difference = max(delta, max_difference)
            if delta > run["config"]["archive_rmse_atol"]:
                raise ValueError(f"E01 control discrepancy on {key}")
            count += 1
    return {"score_checks": count, "max_abs_rmse_difference": max_difference}


def summarize_pairs(rows, tie):
    """Summarize valid paired differences and count near-ties."""
    valid = [r for r in rows if r["delta_q"] is not None]
    summary = {
        "n": len(rows),
        "n_q": len(valid),
        "n_parents": len({r["parent_scene"] for r in rows}),
    }
    outcomes = Counter(direction(row["delta_q"], tie) for row in valid)
    summary.update({"wins": outcomes["win"], "ties": outcomes["tie"], "losses": outcomes["loss"]})
    for field in SCORE_FIELDS:
        # The normalized error is undefined for a perfect raw input. That case can still contribute
        # absolute error and timing measurements.
        common = valid if field == "q" else rows
        a, b = (average(common, f"{name}_{field}") for name in ("candidate", "baseline"))
        summary.update(
            {
                f"candidate_mean_{field}": a,
                f"baseline_mean_{field}": b,
                f"delta_{field}": average(common, f"delta_{field}"),
                f"gain_pct_{field}": 100 * (1 - a / b) if b and a is not None else None,
            }
        )
    if valid:
        parents = sorted({r["parent_scene"] for r in valid})
        parent_deltas = [
            average([r for r in valid if r["parent_scene"] == parent], "delta_q")
            for parent in parents
        ]
        # The pilot has few independent scenes, so enumerate every ordered bootstrap sample of
        # scenes, including repeated choices.
        boot = [mean(sample) for sample in product(parent_deltas, repeat=len(parents))]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        worst = max(valid, key=lambda r: r["delta_q"])
        summary.update(
            {
                "parent_delta_q_min": min(parent_deltas),
                "parent_delta_q_max": max(parent_deltas),
                "descriptive_bootstrap_low_q": float(lo),
                "descriptive_bootstrap_high_q": float(hi),
                "worst_case": worst["case"],
                "worst_delta_q": worst["delta_q"],
            }
        )
    return summary


def paired_tables(run, scores, selection):
    """Match selected trajectories and controls within the same case and reference."""
    pairs, summaries = [], []
    tie = run["config"]["paired_tie_atol"]
    for contrast in selection["contrasts"]:
        candidate, baseline = (contrast[name] for name in ("candidate", "baseline"))
        info = {
            "lane": contrast["lane"],
            "contrast": contrast["contrast"],
            "candidate": candidate["method"],
            "candidate_step": candidate["step"],
            "baseline": baseline["method"],
            "baseline_step": baseline["step"],
        }
        groups, expected = defaultdict(list), Counter()
        for entry in run["cases"]:
            for ref in REFERENCES:
                indexed = [
                    scores.get((entry["case"], pick["method"], pick["step"], ref))
                    for pick in (candidate, baseline)
                ]
                scope_keys = [(entry["split"], ref, *scope) for scope in scopes(entry)]
                expected.update(scope_keys)
                if not all(indexed):
                    continue
                a, b = indexed
                row = {**case_fields(run, entry), **info, "reference": ref}
                for field in SCORE_FIELDS:
                    first, second = a[field], b[field]
                    row.update(
                        {
                            f"candidate_{field}": first,
                            f"baseline_{field}": second,
                            f"delta_{field}": None
                            if first is None or second is None
                            else first - second,
                        }
                    )
                pairs.append(row)
                for key in scope_keys:
                    groups[key].append(row)
        for (split, ref, scope, value), n in expected.items():
            rows = groups[split, ref, scope, value]
            summaries.append(
                {
                    **info,
                    "split": split,
                    "reference": ref,
                    "group": scope,
                    "group_value": value,
                    "expected": n,
                    **summarize_pairs(rows, tie),
                }
            )
    return pairs, summaries


def curve_table(run, scores, traces, selection):
    """Join error measurements to the timing trace at each recorded step."""
    trace_index = {(r["stage"], r["case"], r["method"], r["step"]): r for r in traces}
    coverage = defaultdict(list)
    for entry in run["cases"]:
        for scope in scopes(entry):
            coverage[entry["split"], *scope].append(entry["case"])
    rows = []
    for p in selection["curves"]:
        for (split, group, value), cases in coverage.items():
            for ref in REFERENCES:
                points = []
                for case in cases:
                    row = scores.get((case, p["method"], p["step"], ref))
                    if not row:
                        continue
                    trace = trace_index[row["stage"], case, p["method"], p["step"]]
                    points.append(
                        {
                            **row,
                            "primal_rms": trace.get("primal_rms"),
                            "dual_rms": trace.get("dual_rms"),
                        }
                    )
                fields = (*SCORE_FIELDS, "primal_rms", "dual_rms", "denoiser_seconds")
                rows.append(
                    {
                        "lane": p["lane"],
                        "curve": p["curve"],
                        "method": p["method"],
                        **p["trajectory"],
                        "step": p["step"],
                        "split": split,
                        "group": group,
                        "group_value": value,
                        "reference": ref,
                        "expected": len(cases),
                        "n": len(points),
                        **{field: average(points, field) for field in fields},
                    }
                )
    return rows


def iteration_table(paired, selection):
    """Compare the best iterative and short-budget choices with one call."""
    labels = ("best_iterative", "best_including_one_pass", "short_including_one_pass")
    index = {
        (r["lane"], r["contrast"], r["split"], r["reference"]): r
        for r in paired
        if r["group"] == "all"
    }
    rows = []
    for lane, choices in selection["choices"].items():
        for split in ("development", "legacy"):
            for ref in REFERENCES:
                row = {"lane": lane, "model": choices["model"], "split": split, "reference": ref}
                direct = choices["one_pass"]
                row.update(
                    {
                        "one_pass_method": direct["method"],
                        "one_pass_sigma_255": direct["trajectory"]["sigma_255"],
                    }
                )
                for label in labels:
                    gain = index[lane, f"{label}-vs-one-pass", split, ref]
                    row["one_pass_q"] = gain["baseline_mean_q"]
                    row["one_pass_rgb_rmse"] = gain["baseline_mean_rgb_rmse"]
                    row["n"] = gain["n"]
                    for key in (
                        "candidate",
                        "candidate_step",
                        "candidate_mean_q",
                        "candidate_mean_rgb_rmse",
                        "delta_q",
                        "gain_pct_q",
                        "gain_pct_rgb_rmse",
                        "wins",
                        "ties",
                        "losses",
                        "parent_delta_q_min",
                        "parent_delta_q_max",
                    ):
                        row[f"{label}_{key}"] = gain.get(key)
                rows.append(row)
    return rows


def reference_changes(summary, tie):
    """Flag conclusions whose direction changes with the scoring target."""
    prefix = ("lane", "contrast", "split", "group", "group_value")
    groups = defaultdict(dict)
    for r in summary:
        groups[tuple(r[key] for key in prefix)][r["reference"]] = r
    rows = []
    for key, refs in groups.items():
        row = dict(zip(prefix, key))
        for field in ("q", "rgb_rmse", "dim_rmse", "highlight_rmse"):
            delta = {ref: refs[ref][f"delta_{field}"] for ref in REFERENCES}
            signs = {
                direction(x, tie if field == "q" else 1e-12)
                for x in delta.values()
                if x is not None
            }
            row.update({f"{ref}_delta_{field}": x for ref, x in delta.items()})
            row[f"{field}_sign_reversal"] = {"win", "loss"}.issubset(signs)
        rows.append(row)
    return rows


def figures(report, curves, iteration):
    """Plot quality and runtime across recorded iteration budgets."""
    images = []
    models = list(CONDITIONING)
    root = report / "figures"
    root.mkdir(parents=True, exist_ok=True)
    for style in ("fixed", "tuned"):
        fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True, layout="constrained")
        for i, model in enumerate(models):
            for j, split in enumerate(("development", "legacy")):
                groups = defaultdict(list)
                for row in curves:
                    if (
                        row["lane"] == f"{model}/main"
                        and row["curve"].startswith(style)
                        and row["split"] == split
                        and row["group"] == "all"
                        and row["reference"] == "A"
                    ):
                        groups[row["curve"]].append(row)
                ax = axes[i, j]
                for label, rows in groups.items():
                    rows.sort(key=lambda r: r["step"])
                    ax.plot(
                        [r["step"] for r in rows],
                        [r["q"] for r in rows],
                        marker="o",
                        label=label.removeprefix(f"{style}-").replace("_", " "),
                    )
                ax.set(
                    title=f"{model} · {split}", ylabel="Mean relative RMSE", xlabel="Denoiser calls"
                )
                ax.legend(fontsize=8)
                ax.grid(alpha=0.25)
        destination = root / f"{style}-error-vs-k.png"
        save_figure(fig, destination)
        images.append(destination)
    layouts = ["cornell-dev", "glossy-dev", "rooms-dev", "glossy-held", "rooms-held"]
    fig, axes = plt.subplots(4, 5, figsize=(18, 10), sharex=True, layout="constrained")
    for i, model in enumerate(models):
        for j, layout in enumerate(layouts):
            ax = axes[i, j]
            for spp, color in ((8, "#31708e"), (32, "#9b4225")):
                for method, line in (("fixed-best-scalar", "--"), ("fixed-matched-firefly", "-")):
                    rows = sorted(
                        [
                            r
                            for r in curves
                            if r["lane"] == f"{model}/main"
                            and r["reference"] == "A"
                            and r["group_value"] == f"{layout}/{spp}"
                            and r["curve"] == method
                            and r["group"] == "layout-spp"
                        ],
                        key=lambda r: r["step"],
                    )
                    label = f"{spp} spp · {'scalar' if line == '--' else 'firefly'}"
                    ax.plot(
                        [r["step"] for r in rows],
                        [r["q"] for r in rows],
                        line,
                        marker=".",
                        color=color,
                        label=label,
                    )
            ax.set_title(layout if i == 0 else "")
            if i == len(models) - 1:
                ax.set_xlabel("Denoiser calls")
            if j == 0:
                ax.set_ylabel(f"{model}\nMean relative RMSE")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    destination = root / "fixed-by-scene-spp.png"
    save_figure(fig, destination)
    images.append(destination)
    fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True, layout="constrained")
    for i, model in enumerate(models):
        for j, split in enumerate(("development", "legacy")):
            ax, dim = axes[i, j], axes[i, j].twinx()
            for spp, color in ((8, "#31708e"), (32, "#9b4225")):
                rows = sorted(
                    [
                        r
                        for r in curves
                        if r["lane"] == f"{model}/main"
                        and r["split"] == split
                        and r["reference"] == "A"
                        and r["group"] == "layout-spp"
                        and r["group_value"].startswith("rooms-")
                        and r["group_value"].endswith(f"/{spp}")
                        and r["curve"] == "fixed-matched-firefly"
                    ],
                    key=lambda r: r["step"],
                )
                k = [r["step"] for r in rows]
                ax.plot(k, [r["q"] for r in rows], marker="o", color=color, label=f"{spp} spp q")
                dim.plot(
                    k,
                    [1000 * r["dim_rmse"] for r in rows],
                    linestyle="--",
                    color=color,
                    label=f"{spp} spp dim",
                )
            ax.set(
                title=f"{model} · rooms · {split}",
                ylabel="Mean relative RMSE",
                xlabel="Denoiser calls",
            )
            dim.set_ylabel("Dim luminance RMSE × 1,000")
            ax.legend(fontsize=8, loc="upper left")
            dim.legend(fontsize=8, loc="lower right")
    destination = root / "rooms-dim-vs-k.png"
    save_figure(fig, destination)
    images.append(destination)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, split in zip(axes, ("development", "legacy"), strict=True):
        for row in iteration:
            if (
                row["split"] != split
                or row["reference"] != "A"
                or not row["lane"].endswith("/main")
            ):
                continue
            x, y = row["one_pass_q"], row["best_iterative_gain_pct_q"]
            ax.scatter(x, y)
            ax.annotate(row["model"], (x, y), xytext=(5, 3), textcoords="offset points", fontsize=8)
        ax.axhline(0, color="0.5", linewidth=1)
        ax.set(
            title=split.title(),
            xlabel="One-pass relative RMSE",
            ylabel="Best dev-selected loop gain (%)",
        )
        ax.margins(x=0.2, y=0.15)
    destination = root / "one-pass-error-vs-iteration-gain.png"
    save_figure(fig, destination)
    images.append(destination)
    return {path.relative_to(report).as_posix(): sha256(path) for path in images}


def main():
    """Audit available stages and regenerate the iteration study outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--partial", action="store_true", help="Export the currently verified grid snapshot"
    )
    parser.add_argument(
        "--smoke-only", action="store_true", help="Audit independent smoke recomputation only"
    )
    parser.add_argument(
        "--compare-cpu", help="Also verify the DirectML smoke against this CPU run ID"
    )
    args = parser.parse_args()
    artifact, report = paths(args.run_id)
    run = read_json(report / "run.json")
    if args.compare_cpu:
        audit_backend(artifact, report, run, args.compare_cpu)
    if args.smoke_only:
        print(audit_smoke(artifact, report, run), flush=True)
        return
    scores, traces, missing, audit = {}, [], [], Counter()
    coverage, costs = {}, {}
    for stage in STAGES:
        if stage != "grid" and not (report / f"schedule-{stage}.json").exists():
            if args.partial:
                continue
            raise FileNotFoundError(f"E02 schedule absent for {stage}")
        coverage[stage], costs[stage] = read_stage(
            artifact, report, run, stage, scores, traces, missing, audit
        )
    write_csv(report / "per-case.csv", scores.values())
    write_csv(report / "traces.csv", traces)
    write_csv(
        report / "missing.csv",
        missing,
        fields=(
            list(missing[0])
            if missing
            else ["stage", "split", "case", "method", "step", "status", "error"]
        ),
    )
    verification = {
        "run_sha256": sha256(report / "run.json"),
        "coverage": coverage,
        "costs": costs,
        "checks": dict(audit),
        "smoke": audit_smoke(artifact, report, run),
        "historical": check_historical(run, scores),
        "unique_case_method_step_reference_rows": len(scores),
        "zero_raw_reference_denominators": sum(
            r["zero_raw_error"] for r in scores.values() if r["method"] == "raw"
        ),
        "source_sha256": sha256(Path(__file__)),
        "partial": args.partial,
    }
    if (report / "backend-parity.json").exists():
        verification["backend_parity_sha256"] = sha256(report / "backend-parity.json")
    if not args.partial:
        if (
            missing
            or audit["invariant_failures"]
            or verification["historical"]["score_checks"] != 1170
        ):
            write_json(report / "verification.json", verification)
            raise ValueError("Coverage, invariant or historical-control checks failed")
        selection = read_json(report / "selection.json")
        pairs, summary = paired_tables(run, scores, selection)
        if any(r["expected"] != r["n"] for r in summary):
            raise ValueError("A planned matched contrast has missing cases")
        curves = curve_table(run, scores, traces, selection)
        iteration = iteration_table(summary, selection)
        for name, rows in (
            ("paired", pairs),
            ("summary", summary),
            ("curve-points", curves),
            ("iteration-value", iteration),
            ("reference-sensitivity", reference_changes(summary, run["config"]["paired_tie_atol"])),
        ):
            write_csv(report / f"{name}.csv", rows)
        figures_sha256 = figures(report, curves, iteration)
        write_json(report / "figures.json", figures_sha256)
        verification["selection_sha256"] = sha256(report / "selection.json")
        verification["paired_rows"] = len(pairs)
    stages = ("grid", "boundary", "strength")
    grid = defaultdict(list)
    for r in scores.values():
        if r["reference"] == "A" and r["stage"] in stages and r["method"] != "raw":
            grid[r["stage"], r["method"], r["step"]].append(r)
    grid_fields = (
        "stage",
        "method",
        "model",
        "conditioning",
        "solver",
        "rho",
        "alpha",
        "sigma_255",
        "step",
    )
    failed = Counter((r["stage"], r["method"], r["step"]) for r in missing if r["stage"] in stages)
    grid_output = []
    for key, rows in grid.items():
        grid_output.append(
            {
                **{field: rows[0][field] for field in grid_fields},
                "expected": 18,
                "n": len(rows),
                "n_q": sum(r["q"] is not None for r in rows),
                "missing": failed[key],
                **{
                    f"mean_{field}": average(rows, field)
                    for field in (*SCORE_FIELDS, "denoiser_seconds")
                },
            }
        )
    grid_keys = set(grid)
    for r in missing:
        key = (r["stage"], r["method"], r["step"])
        if r["stage"] in stages and key not in grid_keys:
            grid_keys.add(key)
            grid_output.append(
                {
                    **{field: r[field] for field in grid_fields},
                    "expected": 18,
                    "n": 0,
                    "n_q": 0,
                    "missing": failed[key],
                }
            )
    write_csv(report / "grid.csv", grid_output)
    output_names = ["per-case", "traces", "missing", "grid"]
    if not args.partial:
        output_names += [
            "paired",
            "summary",
            "curve-points",
            "iteration-value",
            "reference-sensitivity",
        ]
    verification["table_sha256"] = {
        f"{name}.csv": sha256(report / f"{name}.csv") for name in output_names
    }
    write_json(report / "verification.json", verification)
    print(coverage, flush=True)


if __name__ == "__main__":
    main()
