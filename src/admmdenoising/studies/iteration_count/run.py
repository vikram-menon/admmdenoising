"""Run E02 jobs with independently resumable case and conditioning groups."""

import argparse
import os
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from admmdenoising.baselines.development import make_scores, timed
from admmdenoising.core.experiment_data import read_json, save_images, sha256, write_json
from admmdenoising.core.metrics import HDRMetrics
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import confidence_blend, penalty_map
from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform, spatial_sigma
from admmdenoising.models.oidn import OIDN
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    check_observation,
    compare_arrays,
    load_assets,
    manifest_for,
    read_references,
    require_hash,
)

CONDITIONING = {
    "frozen": "uniform",
    "1k-uniform": "uniform",
    "1k-spatial": "spatial",
    "oidn": "guides",
}


@dataclass(frozen=True)
class Trajectory:
    """Describe a solver path whose requested step counts can share one execution."""

    model: str
    sigma_255: int | None
    solver: str
    rho: float | None = None
    alpha: float | None = None

    @property
    def group(self):
        """Group jobs that use the same model and noise level."""
        return f"{self.model}-s{self.sigma_255 or 'none'}"

    @property
    def key(self):
        """Distinguish solver and penalty variants within a conditioning group."""
        if self.rho is None:
            return f"{self.group}-{self.solver}"
        return f"{self.group}-{self.solver}-r{self.rho:g}-a{self.alpha:g}"


def grid(config):
    """Enumerate direct and iterative settings in the development sweep."""
    for model in CONDITIONING:
        if model == "frozen":
            sigmas = config["frozen_sigmas"]
        elif model == "oidn":
            sigmas = [None]
        else:
            sigmas = [config["trained_sigma"], *config["trained_sensitivity"]]
        for sigma in sigmas:
            yield Trajectory(model, sigma, "single")
            for rho in config["centers"]:
                yield Trajectory(model, sigma, "scalar", rho, 0.0)
                yield Trajectory(model, sigma, "firefly", rho, 0.9)


def paths(run_id):
    """Resolve validated run IDs to prediction and report directories."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run ID")
    return Path("artifacts/training/followups/E02") / run_id, Path("report/followups/E02") / run_id


def grid_jobs(config):
    """Attach requested scoring steps to the trajectories in the grid."""
    return [
        {
            "trajectory": asdict(job),
            "steps": [1] if job.solver == "single" else config["steps"][1:],
            "save_steps": [],
        }
        for job in grid(config)
    ]


def trajectory(raw, denoise, job, steps, penalty, encoded=None, white=None):
    """Collect scored prefixes using the same production solver as E01."""
    snapshots, trace = {}, []

    def counted(value):
        """Time each denoiser call and retain requested prefixes and first-call diagnostics."""
        before = perf_counter()
        result = denoise(value)
        seconds = perf_counter() - before
        step = len(trace) + 1
        if result.shape != raw.shape or result.dtype != np.float32 or not np.isfinite(result).all():
            raise FloatingPointError(f"Invalid prediction at step {step}")
        trace.append(
            {
                "step": step,
                "denoiser_seconds": seconds,
                "input_negative_fraction": float(np.count_nonzero(value < 0) / value.size),
                "input_above_white_fraction": None
                if white is None
                else float(np.count_nonzero(value > white) / value.size),
                "output_encoded_clipped_fraction": None
                if encoded is None
                else float(np.count_nonzero((encoded[0] < 0) | (encoded[0] > 1)) / encoded[0].size),
            }
        )
        # Step one is the direct comparison for every budget. Copy requested images before
        # subsequent calls can reuse their output buffers.
        if step in steps or step == 1:
            snapshots[step] = result.copy()
        return result

    before = perf_counter()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if job.solver == "blend":
            snapshots[1] = confidence_blend(raw, counted(raw), penalty)
        # Repeated denoising feeds the last output straight back to the model. This control omits
        # the ADMM data and dual updates.
        elif job.solver in ("single", "repeat"):
            value = raw
            for _ in range(max(steps)):
                value = counted(value)
        else:
            result = solve(raw, penalty, counted, max(steps))
            for row, state in zip(trace, result.history, strict=True):
                row.update(asdict(state))
    return snapshots, trace, perf_counter() - before


def penalty_for(job, score):
    """Build the penalty associated with this trajectory and sample score."""
    if job.alpha:
        return penalty_map(score, job.rho, job.alpha)
    return job.rho


def saved_record(folder, provenance):
    """Accept cached results only when provenance and scheduled methods match."""
    path = folder / "record.json"
    receipt = folder / "receipt.json"
    if not receipt.exists():
        return None
    checks = read_json(receipt)
    require_hash(path, checks["record_sha256"])
    if checks["prediction_sha256"]:
        require_hash(folder / "images.npz", checks["prediction_sha256"])
    record = read_json(path)
    expected = {Trajectory(**job["trajectory"]).key for job in provenance["jobs"]}
    if record["provenance"] != provenance or set(record["results"]) != expected:
        raise ValueError(f"Resume metadata mismatch at {folder}")
    return record


def run_group(
    folder,
    provenance,
    bundle,
    metrics,
    raw_metrics,
    score,
    score_seconds,
    models,
    oidn,
    settings,
    tolerances,
):
    """Run one conditioning group and save the requested images and diagnostics."""
    jobs = provenance["jobs"]
    group = Trajectory(**jobs[0]["trajectory"])
    raw = bundle["beauty"]
    cnn = settings["ffdnet"]
    white = cnn["fixed"]["ffdnet_white"] if group.model != "oidn" else None
    encoded = [] if white is not None else None
    images, results, checks = {}, {}, []

    def hook(_model, _args, output):
        """Retain the encoded output before conversion back to linear radiance."""
        encoded[:] = [output.detach().numpy()]

    with ExitStack() as stack:
        conditioning_seconds = 0.0
        if group.model == "oidn":
            native, setup_seconds = timed(lambda: oidn.filter(bundle["albedo"], bundle["normal"]))
            denoise = stack.enter_context(native)
        else:
            model = models[group.model]
            stack.callback(model.register_forward_hook(hook).remove)
            sigma = group.sigma_255 / 255
            if CONDITIONING[group.model] == "spatial":
                sigma, conditioning_seconds = timed(
                    lambda: spatial_sigma(
                        penalty_map(score, cnn["rho"], cnn["maps"][0][1]), cnn["rho"], sigma
                    )
                )
            transform = HDRTransform(cnn["knee"], white)
            denoise, setup_seconds = timed(lambda: FFDNetDenoiser(model, transform, sigma))
        direct = None
        for request in jobs:
            job = Trajectory(**request["trajectory"])
            try:
                penalty, map_seconds = timed(lambda: penalty_for(job, score))
                snapshots, trace, seconds = trajectory(
                    raw, denoise, job, request["steps"], penalty, encoded, white
                )
                if job.solver == "single":
                    direct = snapshots[1]
                elif job.solver in ("scalar", "firefly"):
                    if direct is None:
                        # A supplemental stage may omit the scored single call.
                        direct = denoise(raw)
                    invariant_steps = snapshots if job.solver == "scalar" and job.rho == 1 else [1]
                    for step in invariant_steps:
                        delta, ok = compare_arrays(snapshots[step], direct, tolerances)
                        checks.append(
                            {
                                "method": job.key,
                                "step": step,
                                "kind": "direct",
                                "max_abs": delta,
                                "passed": ok,
                            }
                        )
                        if not ok:
                            raise ValueError(f"Direct-call identity failed at step {step}")
                    if provenance["stage"] == "smoke":
                        for step in request["steps"]:
                            image = solve(raw, penalty, denoise, step).image
                            delta, ok = compare_arrays(snapshots[step], image, tolerances)
                            checks.append(
                                {
                                    "method": job.key,
                                    "step": step,
                                    "kind": "prefix",
                                    "max_abs": delta,
                                    "exact": delta == 0,
                                    "passed": ok,
                                }
                            )
                            if not ok:
                                raise ValueError(f"Independent prefix failed at step {step}")
                scores = {}
                call_seconds = np.cumsum([row["denoiser_seconds"] for row in trace])
                for step in request["steps"]:
                    image = snapshots[step]
                    by_ref = {}
                    for reference, metric in metrics.items():
                        measured = metric.measure(image)
                        raw_rmse = raw_metrics[reference]["rgb_rmse"]
                        measured["q"] = measured["rgb_rmse"] / raw_rmse if raw_rmse else None
                        by_ref[reference] = measured
                    scores[str(step)] = {
                        "metrics": by_ref,
                        "denoiser_seconds": float(call_seconds[step - 1]),
                    }
                    if step in request["save_steps"]:
                        images[f"{job.key}-k{step}"] = image
                results[job.key] = {
                    "status": "ok",
                    "scores": scores,
                    "trace": trace,
                    "trajectory_wall_seconds": seconds,
                    "penalty_seconds": map_seconds,
                }
            except (FloatingPointError, RuntimeError, ValueError, MemoryError) as error:
                results[job.key] = {"status": "failed", "error": str(error)}
                if "snapshots" in locals():
                    for step, image in snapshots.items():
                        images[f"{job.key}-k{step}"] = image
            finally:
                snapshots = {}
    image_path = folder / "images.npz"
    if images:
        save_images(image_path, **images)
    record_path = folder / "record.json"
    record = {
        "provenance": provenance,
        "raw_metrics": raw_metrics,
        "results": results,
        "checks": checks,
        "shared_seconds": {
            "setup": setup_seconds,
            "conditioning": conditioning_seconds,
            "scores": score_seconds,
        },
    }
    write_json(record_path, record)
    write_json(
        folder / "receipt.json",
        {
            "record_sha256": sha256(record_path),
            "prediction_sha256": sha256(image_path) if images else None,
        },
    )
    return record


def smoke_jobs(config, jobs):
    """Request saved pixels at each smoke-test checkpoint for replay."""
    jobs = [
        request
        for request in jobs
        if (
            request["trajectory"]["sigma_255"] in (15, None)
            and request["trajectory"]["rho"] in (None, 0.25, 1)
        )
    ]
    return [{**request, "save_steps": request["steps"]} for request in jobs]


def execute(args):
    """Prepare the backend and resume scheduled case groups under the run manifest."""
    artifact, report = paths(args.run_id)
    config = read_json(args.config)
    e01_config = read_json(Path(config["e01_config"]))
    e01_report = Path(config["e01_report"])
    require_hash(e01_report / "run.json", config["e01_manifest_sha256"])
    e01_manifest = read_json(e01_report / "run.json")
    torch.set_num_threads(e01_config["threads"])
    torch.set_num_interop_threads(1)
    settings, models, assets = load_assets(e01_config)
    inventory = list(case_inventory(Path(e01_config["legacy_root"])))
    if (
        assets != e01_manifest["assets"]
        or [entry for _, entry in inventory] != e01_manifest["cases"]
    ):
        raise ValueError("E02 assets/cases differ from the verified E01 handoff")
    backend = None
    if args.directml_adapter is not None:
        from .directml import activate

        if {entry["resolution"] for _, entry in inventory} != {256}:
            raise ValueError("DirectML E02 exports require 256 × 256 inputs")
        backend, setup_seconds = activate(models, assets, artifact, args.directml_adapter)
        print(
            f"DirectML adapter {args.directml_adapter} setup seconds by model: {setup_seconds}",
            flush=True,
        )
    all_jobs = grid_jobs(config)
    driver = Path(__file__)
    plan = manifest_for(
        args,
        {**config, **e01_config, "protocol": config["protocol"]},
        settings,
        assets,
        inventory,
        [],
    )
    for key in ("methods", "planned_scoring_rows", "planned_prediction_cells"):
        plan.pop(key)
    plan.update(
        {
            "command": f"python -m admmdenoising.studies.iteration_count.run --run-id {args.run_id} --config {args.config}",
            "source_sha256": {**plan["source_sha256"], str(driver): sha256(driver)},
            "e02_config": config,
            "e01_verification_sha256": sha256(e01_report / "verification.json"),
            "selection": "Historical development only, reference A. Legacy is fixed replay.",
            "conditioning": CONDITIONING,
            "grid": all_jobs,
            "planned_development_grid_trajectories": 18 * len(all_jobs),
            "planned_development_grid_prediction_cells": 18
            * sum(len(j["steps"]) for j in all_jobs),
            "timing": {
                "denoiser_seconds": "Cumulative measured adapter calls through the prefix",
                "trajectory_wall_seconds": "Whole executed trajectory including checks and solver diagnostics",
                "shared_seconds": "Separate filter setup, map score construction, and conditioning",
                "limits": "First-call costs included; no render, reference scoring or storage in trajectory wall. "
                "This is a tuning cost, without the independent warmed K timings required by E07.",
            },
        }
    )
    if backend is not None:
        plan["command"] += f" --directml-adapter {args.directml_adapter}"
        plan["device"] = "DirectML FFDNet convolution, CPU HDR transform and solver, CPU OIDN"
        plan["directml"] = backend
    manifest = report / "run.json"
    if manifest.exists():
        saved = read_json(manifest)
        saved.pop("created_utc")
        if saved != plan:
            raise ValueError("Run manifest changed. Use a new run ID for changed inputs or driver")
    else:
        write_json(manifest, {**plan, "created_utc": datetime.now(timezone.utc).isoformat()})
    if args.stage in ("smoke", "smoke-replay"):
        jobs = smoke_jobs(config, all_jobs)
        split = "development"
        inventory = [(case, entry) for case, entry in inventory if case.key == config["smoke_case"]]
        if len(inventory) != 1 or inventory[0][1]["split"] != split:
            raise ValueError("Smoke case must be in development")
        schedule_hash = plan["config_sha256"]
    elif args.stage == "grid":
        jobs, split, schedule_hash = all_jobs, "development", plan["config_sha256"]
    else:
        schedule_path = report / f"schedule-{args.stage}.json"
        schedule = read_json(schedule_path)
        if schedule["run_sha256"] != sha256(manifest):
            raise ValueError(f"Schedule does not match {manifest}")
        if args.stage in ("final-dev", "legacy"):
            require_hash(report / "selection.json", schedule["selection_sha256"])
        jobs, split, schedule_hash = schedule["jobs"], schedule["split"], sha256(schedule_path)
    grouped = defaultdict(list)
    for request in jobs:
        grouped[Trajectory(**request["trajectory"]).group].append(request)
    lock = artifact / f"{args.stage}.lock"
    artifact.mkdir(parents=True, exist_ok=True)
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        failures = 0
        with OIDN(Path(e01_config["oidn"]), e01_config["threads"]) as oidn:
            if oidn.version != assets["oidn"]["version"]:
                raise ValueError("OIDN version changed")
            for case, entry in inventory:
                if entry["split"] != split:
                    continue
                pending = []
                for group, requests in grouped.items():
                    folder = artifact / args.stage / case.key / group
                    prov = {
                        "stage": args.stage,
                        "case": entry["case"],
                        "input_sha256": entry["input_sha256"],
                        "schedule_sha256": schedule_hash,
                        "jobs": requests,
                    }
                    record = saved_record(folder, prov)
                    if record is None or any(
                        r["status"] != "ok" for r in record["results"].values()
                    ):
                        pending.append((group, folder, prov))
                if not pending:
                    print(
                        f"{args.stage} {case.key}: verified {len(grouped)} groups from disk",
                        flush=True,
                    )
                    continue
                bundle = case.observation()
                check_observation(bundle, entry["resolution"], case.spp)
                score, score_seconds = timed(
                    lambda: make_scores(bundle, settings["ffdnet"]["fixed"])["firefly"]
                )
                refs = read_references(case)
                metrics = {
                    ref: HDRMetrics(image, bundle["samples"], settings["ffdnet"]["fixed"])
                    for ref, image in refs.items()
                }
                raw_metrics = {
                    ref: metric.measure(bundle["beauty"]) for ref, metric in metrics.items()
                }
                for group, folder, prov in pending:
                    start = perf_counter()
                    row = run_group(
                        folder,
                        prov,
                        bundle,
                        metrics,
                        raw_metrics,
                        score,
                        score_seconds,
                        models,
                        oidn,
                        settings,
                        e01_config,
                    )
                    bad = sum(result["status"] != "ok" for result in row["results"].values())
                    failures += bad
                    print(
                        f"{args.stage} {case.key} {group}: "
                        f"{len(row['results']) - bad}/{len(row['results'])} trajectories, {perf_counter() - start:.1f}s",
                        flush=True,
                    )
        if failures:
            raise SystemExit(f"{failures} failed trajectories. See group records.")
    finally:
        lock.unlink()


def main():
    """Parse the run stage, backend and configuration for the iteration sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config", default=Path("configs/protocols/iteration_count.json"), type=Path
    )
    parser.add_argument(
        "--directml-adapter", type=int, help="Use the indexed DXGI adapter for FFDNet convolution"
    )
    parser.add_argument(
        "--stage",
        choices=("smoke", "smoke-replay", "grid", "boundary", "strength", "final-dev", "legacy"),
        required=True,
    )
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
