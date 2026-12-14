"""Run E04 with the verified E02 backend and the E03 non-oracle archives."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import source_file
from admmdenoising.studies.iteration_count.directml import activate
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    load_assets,
    manifest_for,
    require_hash,
)
from admmdenoising.studies.sample_statistics.run import frozen, read_case, utc, write_case

from .engine import predict
from .methods import design, grid
from .select import lock


def paths(run_id):
    """Validate the run name before resolving artifact and report directories."""
    if not re.fullmatch("e04-[a-z0-9-]{1,40}", run_id):
        raise ValueError("Invalid E04 run ID")
    return Path("artifacts/training/followups/E04") / run_id, Path("report/followups/E04") / run_id


def verify_history(config):
    """Verify the inherited backend and the non-oracle estimator records."""
    c3 = read_json(Path(config["e03_config"]))
    e2 = Path(c3["e02_report"])
    e3 = Path(config["e03_report"])
    for root, path, h in (
        (e2, "verification", config["e02_verification_sha256"]),
        (e2, "run", c3["e02_run_sha256"]),
        (e2, "selection", c3["e02_selection_sha256"]),
        (e2, "selected-by-k", c3["e02_selected_by_k_sha256"]),
        (e3, "verification", config["e03_verification_sha256"]),
        (e3, "run", config["e03_run_sha256"]),
        (e3, "lock", config["e03_lock_sha256"]),
    ):
        require_hash(root / (path + ".json"), h)
    second, third = (read_json(p / "run.json") for p in (e2, e3))
    for previous in (second, third):
        for name, h in previous["source_sha256"].items():
            require_hash(Path(name), h)
    for key in ("assets", "cases", "dataset_sha256", "settings", "directml"):
        assert second[key] == third[key]
    assert third["config_sha256"] == sha256(Path(config["e03_config"]))
    v2, v3 = (read_json(p / "verification.json") for p in (e2, e3))
    assert not v2["partial"] and v3["missing"] == v3["failed"] == 0
    assert v2["run_sha256"] == c3["e02_run_sha256"] and v3["run_sha256"] == config["e03_run_sha256"]
    require_hash(e2 / "per-case.csv", v2["table_sha256"]["per-case.csv"])
    for name in ("estimators/per-case.csv", "legacy-plan.json", "estimators/manifest.json"):
        path = e3 / name
        require_hash(path, v3["verified_files"][path.as_posix()])
    guard = read_json(e3 / "lock.json")
    assert guard["run_sha256"] == config["e03_run_sha256"]
    assert guard["manifest_sha256"] == sha256(e3 / "estimators/manifest.json")
    assert read_json(e3 / "legacy-plan.json")["selection_lock"] == config["e03_lock_sha256"]
    for name, h in guard["hashes"].items():
        require_hash(e3 / name, h)
    choices = read_json(e2 / "selected-by-k.json")
    assert choices["selection_sha256"] == c3["e02_selection_sha256"]
    selected = read_json(e2 / "selection.json")["choices"]
    estimators = read_json(e3 / "estimators/selection.json")["settings"]
    for model, controls in config["controls"].items():
        key = model + "/main"
        settings = choices["choices"][key]
        assert settings == selected[key]["per_k"]
        assert controls["short"][0] == selected[key]["short_including_one_pass"]["step"]
        weak = selected[key]["best_weaker_strength"]
        assert [weak["step"], weak["trajectory"]["rho"], weak["trajectory"]["alpha"]] == controls[
            "weaker"
        ]
        for label in ("short", "eight", "minimum"):
            if label not in controls:
                continue
            k, rho = controls[label]
            for kind in ("scalar", "matched_firefly"):
                tr = settings[str(k)][kind]["trajectory"]
                assert tr["rho"] == rho and tr["sigma_255"] == (
                    15 if model == "1k-spatial" else None
                )
            if label != "minimum" and model == "1k-spatial":
                assert estimators[f"spatial-{k}"]["winner"] == "pooled-relative"
        assert controls["historical"] == [8, 1 if model == "1k-spatial" else 0.25]
    return second, third, e2, e3


def prepare(args, report):
    """Assemble a reproducible case plan and initialize its model resources."""
    config = read_json(args.config)
    base = read_json(Path(config["base_config"]))
    e2, e3, old, prior = verify_history(config)
    torch.set_num_threads(base["threads"])
    torch.set_num_interop_threads(1)
    settings, models, assets = load_assets(base)
    inventory = list(case_inventory(Path(base["legacy_root"])))
    assert assets == e2["assets"] and [e for _, e in inventory] == e2["cases"]
    for saved in e2["directml"]["exports"].values():
        path = Path(saved["path"])
        require_hash(path, saved["sha256"])
        assert path.with_suffix(".json").exists()
    backend, setup = activate(
        models, assets, Path("artifacts/training/followups/E02") / e2["run_id"], config["adapter"]
    )
    assert backend == e2["directml"]
    plan = manifest_for(args, {**base, **config}, settings, assets, inventory, [])
    files = [
        source_file(f"{n}.py")
        for n in (
            "followup_e04",
            "e04_engine",
            "e04_select",
            "e04_methods",
            "followup_e03",
            "e03_engine",
            "followup_e02",
            "followup_e02_directml",
        )
    ]
    files += [
        Path(config["base_config"]),
        Path(config["e03_config"]),
        Path("tests/studies/input_preprocessing/test_input_preprocessing.py"),
    ]
    plan["source_sha256"].update({str(p): sha256(p) for p in files})
    plan["environment"]["scipy"] = scipy.__version__
    plan["methods"] = {str(n): list(design(config, n)) for n in (8, 32)}
    for methods in plan["methods"].values():
        assert len(methods) == len({m["method"] for m in methods})
    plan["planned_prediction_cells"] = {
        s: sum(len(plan["methods"][str(t["spp"])]) for _, t in inventory if t["split"] == s)
        for s in ("development", "legacy")
    }
    plan["planned_scoring_rows"] = sum(plan["planned_prediction_cells"].values()) * 3
    plan["planned_calls"] = sum(
        m["step"] for _, t in inventory for m in plan["methods"][str(t["spp"])]
    )
    plan.update(
        device=e2["device"],
        hardware=e3["hardware"],
        directml=backend,
        selection=config["selection"],
        e03_legacy_plan=sha256(prior / "legacy-plan.json"),
        e02_scores=sha256(old / "per-case.csv"),
        e03_scores=sha256(prior / "estimators/per-case.csv"),
        e02_report=old.as_posix(),
        grid={str(n): [list(x) for x in grid(config, n)] for n in (8, 32)},
        permutation={
            str(n): np.random.default_rng(config["permutation_seed"]).permutation(n).tolist()
            for n in (8, 32)
        },
        command=f"python -u -m admmdenoising.studies.input_preprocessing.run --run-id {args.run_id} "
        "--stage {pilot,development,legacy,replay}",
        timing=dict(
            total_s="Independent warmed trajectory through K with adapter and diagnostics, plus "
            "required preprocessing, original statistics once, C, W and any variance, pool and scaling.",
            warmup="One raw call per D per case. No prefixes shared in timed inference.",
            excluded="Setup, warmup, reference scoring, output checks after inference, "
            "serialization, input acquisition and rendering. Shared maps timed once per case.",
        ),
    )
    manifest = report / "run.json"
    if manifest.exists():
        saved = read_json(manifest)
        for k in ("revision", "dirty_files"):
            plan[k] = saved[k]
    else:
        dirty = subprocess.check_output(
            ["git", "ls-files", "--others", "--modified", "--exclude-standard"], text=True
        ).splitlines()
        plan["dirty_files"] = {p: sha256(Path(p)) for p in dirty if Path(p).is_file()}
    h = frozen(manifest, plan)
    return plan, h, inventory, models, setup


def check_lock(report, artifact, h):
    """Validate the decision record against the run before legacy evaluation."""
    guard = read_json(report / "lock.json")
    assert guard["run_sha256"] == h and len(guard["dev_receipts"]) == 18
    require_hash(report / "selection.json", guard["selection_sha256"])
    for case, digest in guard["dev_receipts"].items():
        require_hash(artifact / case / "receipt.json", digest)
        read_case(artifact / case)
    return sha256(report / "lock.json")


def run(args):
    """Enforce pilot, development and locked replay order when starting or resuming."""
    assert __debug__, "Run with assertions enabled"
    artifact, report = paths(args.run_id)
    plan, h, inventory, models, setup = prepare(args, report)
    stage, cfg = args.stage, plan["config"]
    split = "legacy" if stage == "legacy" else "development"
    todo = [
        (c, e)
        for c, e in inventory
        if e["split"] == split and (stage not in ("pilot", "replay") or c.key in cfg["smoke_cases"])
    ]
    assert len(todo) == {"development": 18, "legacy": 12, "pilot": 2, "replay": 2}[stage]
    if stage != "pilot":
        # Matching case names are insufficient for reuse. The pilot must cover the exact settings
        # and source files recorded for this run.
        assert read_json(report / "pilot.json")["run_sha256"] == h
    schedule = h
    if stage == "legacy":
        schedule = frozen(
            report / "legacy-plan.json",
            dict(
                run_sha256=h,
                lock=check_lock(report, artifact, h),
                cases=[c.key for c, e in todo],
                methods=plan["methods"],
            ),
        )
    print(stage, h, len(todo), "observations")
    checks = {}
    with OIDN(Path(cfg["oidn"]), cfg["threads"]) as oidn:
        assert oidn.version == plan["assets"]["oidn"]["version"]
        for case, info in todo:
            start = perf_counter()
            meta = dict(
                run_sha256=h,
                schedule_sha256=schedule,
                case=case.key,
                input_sha256=info["input_sha256"],
                split=split,
            )
            folder = artifact / case.key
            expected = plan["methods"][str(case.spp)]
            saved = read_case(folder, meta) if (folder / "receipt.json").exists() else None
            if not saved or stage == "replay":
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        record, images = predict(plan, info, case.observation(), models, oidn)
                    if stage == "replay":
                        assert saved
                        with np.load(folder / "arrays.npz") as z:
                            assert set(z.files) == set(images)
                            for name, image in images.items():
                                assert np.array_equal(z[name], image), name
                        for key, trace in saved["traces"].items():
                            for a, b in zip(record["traces"][key], trace, strict=True):
                                assert all(
                                    a[k] == v for k, v in b.items() if k != "denoiser_seconds"
                                )
                    else:
                        write_case(folder, record, images, meta)
                        saved = read_case(folder, meta)
                except Exception as error:
                    write_json(
                        artifact / "errors" / case.key / f"{os.getpid()}.json",
                        dict(metadata=meta, stage=stage, error=repr(error), time=utc()),
                    )
                    raise
            assert [
                {k: r[k] for k in m} for r, m in zip(saved["rows"], expected, strict=True)
            ] == expected
            checks[case.key] = dict(
                receipt=sha256(folder / "receipt.json"),
                cells=len(expected),
                calls=sum(r["calls"] for r in saved["rows"]),
                archive_max_rms=max(r["e03_rms"] or 0 for r in saved["rows"]),
            )
            print(
                case.key, checks[case.key]["cells"], "cells", round(perf_counter() - start, 2), "s"
            )
    if stage in ("pilot", "replay"):
        frozen(
            report / f"{stage}.json",
            dict(run_sha256=h, checks=checks, exact_replay=stage == "replay"),
        )
    if stage == "development":
        lock(plan, h, artifact, report, inventory)
    write_json(
        artifact / "invocations" / f"{stage}-{os.getpid()}.json",
        dict(
            command=sys.argv,
            complete=utc(),
            run_sha256=h,
            setup=setup,
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/protocols/input_preprocessing.json")
    )
    parser.add_argument(
        "--stage", required=True, choices=("pilot", "development", "legacy", "replay")
    )
    if not __debug__:
        parser.error("Assertions are required")
    run(parser.parse_args())
