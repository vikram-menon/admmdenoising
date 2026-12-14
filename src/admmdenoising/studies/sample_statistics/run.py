"""Run the E03 estimator matrix, conditioning probes, strength grid and isolated oracles."""

import argparse
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import source_file
from admmdenoising.studies.iteration_count.directml import activate
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    check_observation,
    load_assets,
    manifest_for,
    read_references,
    require_hash,
)

from .design import design
from .engine import run_case


def paths(run):
    """Validate the run label before resolving prediction and reporting paths."""
    if not re.fullmatch(r"[a-z0-9-]{1,48}", run):
        raise ValueError("Invalid run")
    return Path("artifacts/training/followups/E03") / run, Path("report/followups/E03") / run


def utc():
    """Timestamp an execution event in UTC."""
    return datetime.now(timezone.utc).isoformat()


def frozen(path, value):
    """Reject a different value for an already recorded plan."""
    if path.exists():
        saved = read_json(path)
        saved.pop("created_utc", None)
        if saved != value:
            raise ValueError(f"Changed provenance at {path}")
    else:
        write_json(path, {**value, "created_utc": utc()})
    return sha256(path)


def prepare(args, artifact, report):
    """Check dependencies and assemble the backend, cases and execution fingerprints."""
    cfg = read_json(args.config)
    ep = Path(cfg["estimator_config"])
    est = read_json(ep)
    old = Path(cfg["e02_report"])
    for name, field in (
        ("run", "run"),
        ("selection", "selection"),
        ("selected-by-k", "selected_by_k"),
    ):
        require_hash(old / f"{name}.json", cfg[f"e02_{field}_sha256"])
    baseline = read_json(old / "run.json")
    verified = read_json(old / "verification.json")
    assert verified["run_sha256"] == cfg["e02_run_sha256"] and not verified["partial"]
    require_hash(old / "per-case.csv", verified["table_sha256"]["per-case.csv"])
    sel = read_json(old / "selection.json")
    choices = read_json(old / "selected-by-k.json")
    assert choices["selection_sha256"] == cfg["e02_selection_sha256"]
    for sid, (model, k, rho, sigma) in est["settings"].items():
        lane = model + "/main"
        assert choices["choices"][lane] == sel["choices"][lane]["per_k"]
        if k < 8:
            assert sel["choices"][lane]["short_including_one_pass"]["step"] == k
        row = choices["choices"][lane][str(k)]
        tr = row["independent_firefly" if sid.endswith("-alt") else "scalar"]["trajectory"]
        assert (tr["rho"], tr["sigma_255"], tr["model"]) == (rho, sigma, model)
    for file, h in baseline["source_sha256"].items():
        require_hash(Path(file), h)
    e01 = read_json(Path(cfg["e01_config"]))
    torch.set_num_threads(e01["threads"])
    torch.set_num_interop_threads(1)
    settings, models, assets = load_assets(e01)
    inventory = list(case_inventory(Path(e01["legacy_root"])))
    assert assets == baseline["assets"] and [v for _, v in inventory] == baseline["cases"]
    assert all(v["resolution"] == 256 for _, v in inventory)
    # Refuse to re-export models in the E02 directory.
    for export in baseline["directml"]["exports"].values():
        graph = Path(export["path"])
        require_hash(graph, export["sha256"])
        assert graph.with_suffix(".json").is_file()
    backend, setup = activate(
        models,
        assets,
        Path("artifacts/training/followups/E02") / baseline["run_id"],
        cfg["adapter"],
    )
    assert backend == baseline["directml"]
    plan = manifest_for(args, {**e01, **cfg}, settings, assets, inventory, [])
    for field in ("methods", "planned_prediction_cells", "planned_scoring_rows"):
        plan.pop(field)
    code = [
        source_file(name)
        for name in (
            "followup_e03.py",
            "e03_design.py",
            "e03_engine.py",
            "e03_maps.py",
            "e03_oracle.py",
            "followup_e02_directml.py",
        )
    ]
    code += [
        Path(cfg["e01_config"]),
        ep,
        Path("tests/studies/sample_statistics/test_sample_statistics.py"),
    ]
    plan["source_sha256"].update({str(p): sha256(p) for p in code})
    plan.update(
        estimators=est,
        directml=backend,
        device=baseline["device"],
        hardware=read_json(old / "hardware.json"),
        e02_scores_sha256=verified["table_sha256"]["per-case.csv"],
        command=f"python -u -m admmdenoising.studies.sample_statistics.run --run-id {args.run_id} --stage "
        "{pilot,development,legacy} --estimators configs/protocols/sample_estimators.json",
        selection="Lock all non-oracle selections on development A before legacy. No test-v2.",
        timing={
            "solver": "First adapter + recurrence with validation and residuals through prefix",
            "map": "Historical make_scores when used, estimator-specific time, weighting and C, separate setup",
            "auxiliary": "Both half calls and transforms included in split map time",
            "exclusions": "Model loading, I/O, scoring, rendering. No warmed or equal-time claim.",
        },
    )
    start_keys = list(design(plan, "development"))
    assert len(start_keys) == len(set(start_keys))
    plan["development_template"] = [list(k) for k in start_keys]
    plan["planned_development"] = {s: n * 18 for s, n in Counter(x[0] for x in start_keys).items()}
    plan["legacy_rule"] = cfg["strength_legacy"]
    plan["planned_legacy_fixed"] = {
        "estimators": 4752,
        "conditioning": 12 * 330,
        "oracle": 12 * 9 * 58,
    }
    h = frozen(report / "run.json", plan)
    eh = frozen(
        report / "estimators/manifest.json",
        dict(
            run_id=args.run_id,
            run_sha256=h,
            plan_relative="../run.json",
            configuration=est,
            configuration_sha256=sha256(ep),
            cases=[e["case"] for _, e in inventory],
            template=[list(k) for k in start_keys if k[0] == "estimators"],
            expected_scored=35640,
            uses_reference=False,
            reference_access="scoring and selection only",
        ),
    )
    return plan, models, inventory, h, eh, setup


def write_case(folder, record, arrays, metadata):
    """Bind the saved prediction arrays and metadata to a completion receipt."""
    path = folder / "arrays.npz"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "receipt.json").exists():
        raise RuntimeError(f"Refusing overwrite of verified case {folder}")
    pending = folder / "pending.npz"
    np.savez(pending, **arrays)
    pending.replace(path)
    record.update(metadata=metadata, bytes=path.stat().st_size, arrays_sha256=sha256(path))
    write_json(folder / "record.json", record)
    write_json(folder / "receipt.json", dict(sha256=sha256(folder / "record.json"), finished=utc()))


def read_case(folder, metadata=None, verify=True):
    """Check receipt identity and optionally verify the stored array digest."""
    receipt = read_json(folder / "receipt.json")
    require_hash(folder / "record.json", receipt["sha256"])
    record = read_json(folder / "record.json")
    if metadata is not None and metadata != record["metadata"]:
        raise ValueError(f"Resume mismatch {folder}")
    if verify:
        require_hash(folder / "arrays.npz", record["arrays_sha256"])
    return record


def key(row):
    """Identify one logical experiment cell across the estimator and control sections."""
    return (
        row["section"],
        row["setting"],
        row["control"],
        row["conditioning"],
        row["penalty"],
        row["step"],
        row["map_reference"],
    )


def lock_check(report, h, eh):
    """Require the development selection to match the run before returning strengths."""
    lock = read_json(report / "lock.json")
    assert (lock["run_sha256"], lock["manifest_sha256"]) == (h, eh)
    for path, expected in lock["hashes"].items():
        require_hash(report / path, expected)
    return read_json(report / "selection.json")["strength"]


def run(args, artifact, report):
    """Execute the requested stage and reuse previously verified case outputs."""
    plan, models, inventory, h, eh, setup = prepare(args, artifact, report)
    cfg = plan["config"]
    stage = args.stage
    split = "legacy" if stage == "legacy" else "development"
    pilot = cfg["smoke_cases"]
    schedule_sha = h
    chosen = None
    if stage != "pilot":
        smoke = read_json(report / "pilot.json")
        assert smoke["run_sha256"] == h and smoke["passed"]
        if split == "legacy":
            chosen = lock_check(report, h, eh)
            schedule_sha = frozen(
                report / "legacy-plan.json",
                dict(
                    run_sha256=h,
                    selection_lock=sha256(report / "lock.json"),
                    template=[list(j) for j in design(plan, split, chosen)],
                ),
            )
    expected = list(design(plan, split, chosen))
    assert len(expected) == len(set(expected))
    count = sum(r[0] == "estimators" for r in expected)
    assert count == 396
    todo = [
        (case, e)
        for case, e in inventory
        if e["split"] == split and (stage != "pilot" or case.key in pilot)
    ]
    assert len(todo) == {"pilot": 2, "development": 18, "legacy": 12}[stage]
    print(
        stage,
        Counter(row[0] for row in expected),
        "free GiB",
        round(shutil.disk_usage(".").free / 2**30, 2),
    )
    with OIDN(Path(cfg["oidn"]), cfg["threads"]) as oidn:
        assert oidn.version == plan["assets"]["oidn"]["version"]
        for case, e in todo:
            before = perf_counter()
            meta = dict(
                run_sha256=h,
                schedule_sha256=schedule_sha,
                case=case.key,
                input_sha256=e["input_sha256"],
                stage="pilot" if case.key in pilot else split,
                split=split,
            )
            folders = [artifact / "estimators" / case.key]
            if split == "legacy":
                folders.append(artifact / "oracle" / case.key)
            saved = [read_case(f, meta) if (f / "receipt.json").exists() else None for f in folders]
            if all(saved):
                assert sorted(key(r) for d in saved for r in d["rows"]) == sorted(expected)
                print("verified", case.key)
                continue
            try:
                bundle = case.observation()
                check_observation(bundle, e["resolution"], case.spp)
                # Development predictions must be constructible from noisy observations alone. Only
                # the separate legacy oracle receives references.
                targets = read_references(case) if split == "legacy" else None
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    results = run_case(
                        bundle,
                        plan,
                        split,
                        chosen,
                        models,
                        oidn,
                        oracle_targets=targets,
                        pilot=case.key in pilot,
                    )
                assert sorted(key(r) for d, _ in results for r in d["rows"]) == sorted(expected)
                for pos, folder in enumerate(folders):
                    data, arrays = results[pos]
                    if saved[pos]:
                        assert sorted((key(r), r["pid"]) for r in saved[pos]["rows"]) == sorted(
                            (key(r), r["pid"]) for r in data["rows"]
                        )
                    else:
                        write_case(folder, data, arrays, meta)
                print(
                    case.key,
                    len(expected),
                    "cells",
                    sum(d["actual_calls"] for d, _ in results) + 8,
                    "calls",
                    round(perf_counter() - before, 1),
                    "seconds",
                    flush=True,
                )
                del results, arrays, data, bundle
            except Exception as exc:
                write_json(
                    artifact / "errors" / case.key / (str(os.getpid()) + ".json"),
                    dict(metadata=meta, error=repr(exc), date=utc()),
                )
                raise
    write_json(
        artifact / "invocations" / f"{stage}-{os.getpid()}.json",
        dict(run_sha256=h, command=sys.argv, setup=setup, completed=utc()),
    )


def main():
    """Parse the run settings and select the estimator execution stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("pilot", "development", "legacy"), required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/protocols/sample_statistics.json")
    )
    parser.add_argument("--estimators", type=Path, required=True)
    args = parser.parse_args()
    assert __debug__ and args.estimators == Path(read_json(args.config)["estimator_config"])
    artifact, report = paths(args.run_id)
    artifact.mkdir(parents=True, exist_ok=True)
    lock = artifact / "running.lock"
    with lock.open("x") as out:
        out.write(str(os.getpid()))
    try:
        run(args, artifact, report)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
