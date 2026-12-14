"""Execute the fixed E01 matrix on the original development and legacy splits."""

import argparse
import os
import platform
import re
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from admmdenoising.baselines.development import identity, make_scores, timed
from admmdenoising.core.experiment_data import cases, read_json, save_images, sha256, write_json
from admmdenoising.core.metrics import HDRMetrics
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import (
    ColorFFDNet,
    FFDNetDenoiser,
    HDRTransform,
    load_pretrained,
    spatial_sigma,
)
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import source_file

SPLITS = {"development": ("development", 18), "legacy": ("heldout", 12)}
SOLVERS = ("single", "scalar", "firefly")
REFERENCES = ("A", "B", "mean-AB")
ROWS = (
    ("frozen", "uniform"),
    ("frozen", "spatial"),
    ("1k-uniform", "uniform"),
    ("1k-spatial", "spatial"),
    ("2k-uniform", "uniform"),
    ("2k-spatial", "spatial"),
    ("1k-uniform", "spatial"),
    ("1k-spatial", "uniform"),
)


@dataclass(frozen=True)
class Method:
    """Specify one combination of checkpoint, conditioning and solver."""

    model: str
    conditioning: str
    solver: str
    rho: float | None = None
    strength: float | None = None
    sigma_255: int | None = None
    step: int = 0

    @property
    def key(self):
        """Construct the stable result key, including the unfiltered baseline."""
        if self.model == "raw":
            return "raw"
        return f"{self.model}-{self.conditioning}-{self.solver}"

    @property
    def score(self):
        """Request a dominance score only for a spatial firefly penalty."""
        return "firefly" if self.solver == "firefly" else None


def matrix(settings):
    """Enumerate the fixed checkpoint and denoiser comparisons."""
    cnn = settings["ffdnet"]
    strength = cnn["maps"][0][1]
    methods = [Method("raw", "none", "raw")]
    for model, conditioning in (*ROWS, ("oidn", "guides")):
        rho = settings["oidn_rho"] if model == "oidn" else cnn["rho"]
        sigma = cnn["sigma_255"] if model != "oidn" else None
        for solver in SOLVERS:
            methods.append(
                Method(
                    model,
                    conditioning,
                    solver,
                    rho if solver != "single" else None,
                    strength if solver == "firefly" else None,
                    sigma,
                    1 if solver == "single" else cnn["fixed"]["iterations"],
                )
            )
    return methods


def require_hash(path, expected):
    """Verify a required asset before passing its digest to the manifest."""
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return digest


def load_assets(config):
    """Check the original settings and restore each registered network."""
    original = read_json(Path(config["frozen_record"]))
    settings_path = Path(config["settings"])
    settings_hash = require_hash(settings_path, original["settings_sha256"])
    settings = read_json(settings_path)
    cnn = settings["ffdnet"]
    if (
        cnn["rho"],
        cnn["knee"],
        cnn["sigma_255"],
        cnn["maps"][0],
        cnn["fixed"]["ffdnet_white"],
        cnn["fixed"]["iterations"],
        settings["oidn_rho"],
    ) != (1.0, 0.12, 15, ["firefly", 0.9], 4.0, 8, 0.25):
        raise ValueError("The frozen settings disagree with the E01 protocol")
    root = Path(config["legacy_root"])
    dataset_hash = require_hash(root / "dataset.json", original["dataset_sha256"])
    if dataset_hash != settings["dataset_sha256"]:
        raise ValueError("Settings refer to a different dataset")
    published_path = Path(config["published"])
    published = require_hash(published_path, original["checkpoint_sha256"])
    library = Path(config["oidn"])
    require_hash(library, original["oidn_library_sha256"])
    library_files = {str(p): sha256(p) for p in sorted(library.parent.glob("*.dll"))}
    models = {"frozen": load_pretrained(published_path, "cpu")}
    assets = {
        "frozen": {"path": str(published_path), "sha256": published},
        "oidn": {
            "path": str(library),
            "sha256": original["oidn_library_sha256"],
            "version": original["oidn_version"],
            "dlls": library_files,
        },
    }
    records = Path(config["training_records"])
    lineage = read_json(records / "checkpoint-lineage.json")
    for updates in (1000, 2000):
        path = Path(config["full_frame"][str(updates)])
        record_path = records / f"training-status-{updates}.json"
        status = read_json(record_path)
        digest = require_hash(path, status["checkpoint_sha256"])
        state = torch.load(path, weights_only=True, map_location="cpu")
        provenance = state["provenance"]
        if (
            state["update"] != updates
            or status["updates_per_arm"] != updates
            or provenance != status["provenance"]
            or provenance["settings_sha256"] != settings_hash
            or provenance["pretrained_sha256"] != published
            or provenance["training"]["updates_per_arm"] != updates
            or set(state["model"]) != {"uniform", "spatial"}
            or (updates == 1000 and digest != lineage["parent_checkpoint_sha256"])
        ):
            raise ValueError(f"Unexpected training provenance for {path}")
        for arm in ("uniform", "spatial"):
            key = f"{updates // 1000}k-{arm}"
            models[key] = ColorFFDNet().eval()
            models[key].load_state_dict(state["model"][arm], strict=True)
            assets[key] = {
                "path": str(path),
                "sha256": digest,
                "state_key": arm,
                "updates": updates,
                "training_seed": provenance["training"]["seed"],
                "training_corpus_sha256": provenance["corpus_sha256"],
                "training_status_sha256": sha256(record_path),
            }
    return settings, models, assets


def case_inventory(root):
    """Hash only the historical development and already-seen heldout bundles."""
    index = read_json(root / "dataset.json")
    for label, (split, count) in SPLITS.items():
        observed = list(cases(root, split))
        if len(observed) != count:
            raise ValueError(f"Expected {count} {label} cases, got {len(observed)}")
        layouts = {row["id"]: row for row in index["layouts"] if row["split"] == split}
        for case in observed:
            layout = layouts[case.layout]
            manifest_path = root / layout["manifest"]
            manifest = read_json(manifest_path)
            refs = {
                r["identity"]["repeat"]: r
                for r in manifest["records"]
                if r["identity"]["kind"] == "reference"
            }
            yield (
                case,
                {
                    **identity(case),
                    "split": label,
                    "parent_scene": case.layout,
                    "resolution": case.input_record["identity"]["settings"]["resolution"],
                    "render_seeds": case.input_record["identity"]["seeds"],
                    "input_path": str(case.input_path),
                    "scene_manifest": str(manifest_path),
                    "scene_manifest_sha256": sha256(manifest_path),
                    "scene_settings": manifest["settings"]["layout"],
                    "references": {
                        name: {
                            "path": str(manifest_path.parent / refs[i]["file"]),
                            "sha256": refs[i]["sha256"],
                            "seeds": refs[i]["identity"]["seeds"],
                        }
                        for i, name in enumerate(("A", "B"), 1)
                    },
                },
            )


def read_references(case):
    """Load both reference streams and their mean for scoring."""
    a = case.reference().astype(np.float64)
    with np.load(case.second_reference_path, allow_pickle=False) as data:
        b = data["beauty"].astype(np.float64)
    return dict(zip(REFERENCES, (a, b, (a + b) / 2)))


def check_observation(bundle, size, spp):
    """Validate render channels and reconstruct the noisy mean from individual rays."""
    shape = (size, size, 3)
    for name, expected in {
        "beauty": shape,
        "normal": shape,
        "albedo": shape,
        "depth": shape[:2],
        "samples": (spp, *shape),
    }.items():
        value = bundle[name]
        if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} shape, alignment, precision or finiteness")
    reconstructed = bundle["samples"].mean(axis=0, dtype=np.float64).astype(np.float32)
    if reconstructed.tobytes() != bundle["beauty"].tobytes():
        raise ValueError("The linear sample mean did not reproduce the raw image bytes")


def compare_arrays(value, expected, config):
    """Return the largest pixel discrepancy and whether it meets tolerance."""
    maximum = float(np.max(np.abs(value - expected)))
    ok = bool(
        np.allclose(value, expected, atol=config["invariant_atol"], rtol=config["invariant_rtol"])
    )
    return maximum, ok


def evaluate_method(raw, method, denoise, penalty, single, config, *, white=None, encoded=None):
    """Call the original adapter and solver, recording output and input invariants."""
    checks, trace = [], []
    total_denoise = instrumentation = 0.0
    calls = 0

    def compare(label, step, value, expected):
        """Record the largest deviation at this step without changing the prediction."""
        maximum, passed = compare_arrays(value, expected, config)
        checks.append({"check": label, "step": step, "max_abs": maximum, "passed": passed})

    def observed(step, value):
        """Check first-call inputs and the unit scalar penalty invariant."""
        nonlocal instrumentation
        start = perf_counter()
        # At unit scalar penalty the ADMM update preserves z + u = y, so each new denoiser input
        # should reproduce the original observation up to rounding.
        if step == 1 or method.rho == 1.0 and method.solver == "scalar":
            compare("denoiser-input-vs-raw", step, value, raw)
        instrumentation += perf_counter() - start

    def counted(image):
        """Time the denoiser separately from validation and trace collection."""
        nonlocal calls, total_denoise, instrumentation
        calls += 1
        start = perf_counter()
        result = denoise(image)
        total_denoise += perf_counter() - start
        start = perf_counter()
        if result.shape != raw.shape or result.dtype != np.float32 or not np.isfinite(result).all():
            raise FloatingPointError(f"Invalid prediction from {method.key} at call {calls}")
        trace.append(
            {
                "step": calls,
                "input_negative_fraction": float(np.count_nonzero(image < 0) / image.size),
                "input_above_white_fraction": None
                if white is None
                else float(np.count_nonzero(image > white) / image.size),
                "output_encoded_clipped_fraction": None
                if encoded is None
                else float(np.count_nonzero((encoded[0] < 0) | (encoded[0] > 1)) / encoded[0].size),
            }
        )
        if single is not None and (calls == 1 or method.rho == 1.0 and method.solver == "scalar"):
            compare("denoiser-output-vs-single", calls, result, single)
        instrumentation += perf_counter() - start
        return result

    start = perf_counter()
    if method.solver == "single":
        prediction = counted(raw)
    else:
        solution = solve(raw, penalty, counted, method.step, observe_input=observed)
        prediction = solution.image
        for row, step in zip(trace, solution.history, strict=True):
            row.update(asdict(step))
    wall = perf_counter() - start
    return prediction, {
        "forward_calls": calls,
        "denoiser_seconds": total_denoise,
        "inference_wall_seconds": wall,
        "instrumentation_seconds": instrumentation,
        "trace": trace,
        "invariants": checks,
        "invariants_passed": all(check["passed"] for check in checks),
    }


def predict(bundle, methods, models, oidn, settings, config):
    """Inference accepts low-spp data only. References are loaded later."""
    raw = bundle["beauty"]
    cnn = settings["ffdnet"]
    fixed = cnn["fixed"]
    rho, sigma = cnn["rho"], cnn["sigma_255"] / 255
    strength = cnn["maps"][0][1]
    transform = HDRTransform(cnn["knee"], fixed["ffdnet_white"])
    score, score_seconds = timed(lambda: make_scores(bundle, fixed)["firefly"])
    weight, weight_seconds = timed(lambda: penalty_map(score, rho, strength))
    oidn_weight, oidn_weight_seconds = timed(
        lambda: penalty_map(score, settings["oidn_rho"], strength)
    )
    spatial, spatial_seconds = timed(lambda: spatial_sigma(weight, rho, sigma))
    images = {
        "raw": raw,
        "firefly-score": score,
        "ffdnet-weight": weight,
        "oidn-weight": oidn_weight,
        "spatial-sigma": spatial,
    }
    results = {"raw": {"status": "ok", "forward_calls": 0, "trace": [], "invariants": []}}
    for model, conditioning in (*ROWS, ("oidn", "guides")):
        group = [
            method
            for method in methods
            if (method.model, method.conditioning) == (model, conditioning)
        ]
        with ExitStack() as stack:
            encoded = []

            def log_encoded(_model, _inputs, output):
                """Capture encoded predictions for diagnostics before HDR decoding."""
                encoded[:] = [output.detach().numpy()]

            try:
                if model == "oidn":
                    native, setup = timed(lambda: oidn.filter(bundle["albedo"], bundle["normal"]))
                    denoise = stack.enter_context(native)
                else:
                    handle = models[model].register_forward_hook(log_encoded)
                    stack.callback(handle.remove)
                    noise = spatial if conditioning == "spatial" else sigma
                    denoise, setup = timed(lambda: FFDNetDenoiser(models[model], transform, noise))
                _, warmup = timed(lambda: denoise(raw))
            except (FloatingPointError, MemoryError, RuntimeError, ValueError) as error:
                for method in group:
                    results[method.key] = {"status": "failed", "error": str(error)}
                continue
            single = group[0].key
            for method in group:
                is_firefly = method.solver == "firefly"
                uses_map = is_firefly or conditioning == "spatial"
                mapped_penalty = oidn_weight if model == "oidn" else weight
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        image, result = evaluate_method(
                            raw,
                            method,
                            denoise,
                            mapped_penalty if is_firefly else method.rho,
                            images.get(single),
                            config,
                            white=None if model == "oidn" else transform.white,
                            encoded=None if model == "oidn" else encoded,
                        )
                    images[method.key] = image
                    results[method.key] = {
                        **result,
                        "status": "ok" if result["invariants_passed"] else "invariant-failed",
                        "setup_seconds": setup,
                        "shared_warmup_seconds": warmup,
                        "score_seconds": score_seconds if uses_map else 0.0,
                        "penalty_seconds": (
                            oidn_weight_seconds if model == "oidn" else weight_seconds
                        )
                        if uses_map
                        else 0.0,
                        "conditioning_seconds": spatial_seconds
                        if conditioning == "spatial"
                        else 0.0,
                    }
                except (FloatingPointError, MemoryError, RuntimeError, ValueError) as error:
                    results[method.key] = {"status": "failed", "error": str(error)}
    return images, results


def output_paths(run_id):
    """Validate the run name and locate the artifact and report trees."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Use a run ID containing only letters, digits, underscores or hyphens")
    return Path("artifacts/training/followups/E01") / run_id, Path("report/followups/E01") / run_id


def load_saved(artifact, entry, methods):
    """Reject saved cases with different inputs, method coverage or output evidence."""
    folder = artifact / entry["split"] / entry["case"]
    record_path, image_path = folder / "metrics.json", folder / "images.npz"
    if not record_path.is_file():
        return None
    row = read_json(record_path)
    if row["case"] != entry or set(row["results"]) != {m.key for m in methods}:
        raise ValueError(f"Case metadata conflicts with the run manifest: {record_path}")
    require_hash(image_path, row["prediction_sha256"])
    return row


def save_case(case, entry, artifact, methods, models, oidn, settings, config):
    """Store all model predictions and their case-level measurements together."""
    started = perf_counter()
    bundle = case.observation()
    check_observation(bundle, entry["resolution"], case.spp)
    images, results = predict(bundle, methods, models, oidn, settings, config)
    references = read_references(case)
    hdr = {
        key: HDRMetrics(ref, bundle["samples"], settings["ffdnet"]["fixed"])
        for key, ref in references.items()
    }
    for key, result in results.items():
        if key in images:
            result["metrics"] = {
                label: metric.measure(images[key]) for label, metric in hdr.items()
            }
    folder = artifact / entry["split"] / case.key
    image_path = folder / "images.npz"
    save_images(image_path, **images)
    row = {
        "case": entry,
        "prediction_path": str(image_path),
        "prediction_sha256": sha256(image_path),
        "case_wall_seconds": perf_counter() - started,
        "results": results,
    }
    write_json(folder / "metrics.json", row)
    return row


def manifest_for(args, config, settings, assets, inventory, methods):
    """Record the source revision, data identities and fixed evaluation settings."""
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    code = [
        source_file(name)
        for name in (
            "followup_e01.py",
            "development.py",
            "experiment_data.py",
            "ffdnet.py",
            "metrics.py",
            "oidn.py",
            "solver.py",
            "weights.py",
        )
    ]
    config_path = args.config
    return {
        "run_id": args.run_id,
        "protocol": config["protocol"],
        "command": f"python -m admmdenoising.studies.pilot_checkpoints.run --run-id {args.run_id} --config {config_path}",
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "config": config,
        "revision": revision,
        "source_sha256": {str(path): sha256(path) for path in code},
        "settings_sha256": sha256(Path(config["settings"])),
        "settings": settings,
        "assets": assets,
        "dataset_sha256": sha256(Path(config["legacy_root"]) / "dataset.json"),
        "device": "cpu",
        "inference_precision": "float32",
        "metric_precision": "float64",
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": sys.executable,
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
            "logical_cpus": os.cpu_count(),
            "torch": str(torch.__version__),
            "torch_backend": torch.__config__.show(),
            "numpy": np.__version__,
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        },
        "timing": {
            "inference": "Perf-counter wall time of warm solver or single call, including diagnostics",
            "denoiser": "Sum of adapter-call wall times within inference",
            "setup_and_maps": "Measured separately and attributed to every individual method that uses them",
            "warmup": "One extra call shared by the three solvers of each model/conditioning in each case",
            "excluded_from_inference": "Bundle load, map building, setup, warmup, scoring and compression",
        },
        "references": list(REFERENCES),
        "primary_reference": "A",
        "selection": "none; fixed E01 settings",
        "methods": [{"method": m.key, "score": m.score, **asdict(m)} for m in methods],
        "planned_scoring_rows": len(inventory) * len(methods) * len(REFERENCES),
        "planned_prediction_cells": {
            label: count * len(methods) for label, (_, count) in SPLITS.items()
        },
        "cases": [entry for _, entry in inventory],
    }


def execute(args):
    """Initialize or resume the registered comparison on eligible pilot observations."""
    artifact, report = output_paths(args.run_id)
    config = read_json(args.config)
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    settings, models, assets = load_assets(config)
    methods = matrix(settings)
    inventory = list(case_inventory(Path(config["legacy_root"])))
    plan = manifest_for(args, config, settings, assets, inventory, methods)
    path = report / "run.json"
    artifact.mkdir(parents=True, exist_ok=True)
    lock = artifact / "running.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        if path.exists():
            recorded = read_json(path)
            recorded_plan = {key: value for key, value in recorded.items() if key != "created_utc"}
            if recorded_plan != plan:
                raise ValueError(
                    "Manifest mismatch. Use a new run ID after a code, data or environment change"
                )
        else:
            if any(artifact.glob("*/*/*/metrics.json")):
                raise ValueError("Cannot reuse predictions without their original manifest")
            write_json(path, {**plan, "created_utc": datetime.now(timezone.utc).isoformat()})
        if args.smoke:
            select = set(config["smoke_cases"])
            inventory = [(case, entry) for case, entry in inventory if case.key in select]
            if len(inventory) != len(select) or any(
                e["split"] != "development" for _, e in inventory
            ):
                raise ValueError("E01 smoke cases must be present in historical development")
        failed = 0
        with OIDN(Path(config["oidn"]), config["threads"]) as oidn:
            if (
                oidn.version != settings["oidn_version"]
                or oidn.version != assets["oidn"]["version"]
            ):
                raise ValueError("OIDN version conflicts with the historical settings")
            for case, entry in inventory:
                row = load_saved(artifact, entry, methods)
                reused = row is not None and all(
                    r["status"] == "ok" for r in row["results"].values()
                )
                if not reused:
                    row = save_case(case, entry, artifact, methods, models, oidn, settings, config)
                good = sum(r["status"] == "ok" for r in row["results"].values())
                failed += len(methods) - good
                status = "verified/reused" if reused else f"{row['case_wall_seconds']:.1f}s"
                print(
                    f"{entry['split']} {case.key}: {good}/{len(methods)} cells ({status})",
                    flush=True,
                )
        if failed:
            raise SystemExit(
                f"{failed} unsuccessful E01 cells. See saved case status and the report command."
            )
    finally:
        lock.unlink()


def main():
    """Parse the pilot run configuration and execution options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/protocols/pilot_checkpoints.json")
    )
    parser.add_argument("--smoke", action="store_true")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
