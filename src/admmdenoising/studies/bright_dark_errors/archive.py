"""Read-only join of the E05 audit data, E06 aliases, receipts and prediction bytes."""

import csv
import gzip
import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

from admmdenoising.core.experiment_data import git as git
from admmdenoising.paths import archive_run_id, source_file
from admmdenoising.studies.pooled_variance.data import (
    filename,
    immutable,
    read_inputs,
    read_json,
    sha256,
    write_json,
)

from .metrics import POLICY

CONFIG = Path("configs/protocols/bright_dark_errors.json")
CFG = read_json(CONFIG)
ID = CFG["id"]
SPLIT = "audit-v2"
REPORT = Path("report/followups/E08") / ID
ART = Path("artifacts/training/followups/E08") / ID
V5 = Path("results/records/pooled_variance")
V6 = Path("results/records/denoiser_transfer")
DATA = Path("data/renders/v2") / SPLIT
ROOT5 = Path("artifacts/training/followups/E05") / archive_run_id(V5) / "audit"
ROOT6 = Path("artifacts/training/followups/E06") / archive_run_id(V6)
REFS = ("mean", "A", "B")
SOURCE = Path("src/admmdenoising")
RUN = REPORT / "run.json"
ROADMAP = Path("report/EXPERIMENT_ROADMAP.md")


def check(value, message):
    """Raise a validation error with the offending record or path."""
    if not value:
        raise ValueError(message)


def verify(path, expected):
    """Require a matching file digest before accepting an archived input."""
    check(sha256(path) == expected, f"SHA-256 mismatch {path}")
    return expected


def read_rows(path):
    """Stream named fields from a plain or compressed measurement table."""
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def utc():
    """Use an aware UTC timestamp for elapsed-time checks across restarts."""
    return datetime.now(timezone.utc)


def guard(entry):
    """Reject observations outside the declared audit grid or with inconsistent keys."""
    if entry["split"] != SPLIT or CFG["split"] != SPLIT:
        raise ValueError("Only E08 audit observations are permitted")
    parent, s, r = entry["parent"], entry["spp"], entry["repeat"]
    check(
        re.fullmatch(r"[a-z0-9-]+", parent)
        and entry["layout"] == parent
        and entry["case"] == f"{parent}/{s:02d}spp-r{r}"
        and s in (8, 32)
        and r in (1, 2, 3)
        and entry["resolution"] == 256
        and entry["dataset"] == "v2"
        and not entry["unresolved"],
        "Unexpected observation",
    )


def sources():
    """Check the upstream run records and collect digests for the audit inputs."""
    check(
        __debug__ and POLICY == CFG["metrics"] and list(REFS) == CFG["references"],
        "Scoring policy mismatch or assertions disabled",
    )
    out = {}
    for base, key, files in (
        (
            V5,
            "hashes",
            ["lock.json", "transfer-environment.json", "checksums.csv", "verification.json"],
        ),
        (
            V6,
            "sha256",
            [
                "lock.json",
                "run.json",
                "coverage.json",
                "method-registry.json",
                "cases.json",
                "selected-by-k.json",
                "per-case.csv.gz",
                "summary.csv",
                "matched-summary.csv",
                "verification.json",
            ]
            + [f"stages/{m}-locked.json" for m in ["none", *CFG["models"]]],
        ),
    ):
        close = base / "closeout.json"
        out[close.as_posix()] = verify(close, CFG[base.parent.name.lower() + "_closeout"])
        hashes = read_json(close)[key]
        for name in files:
            p = base / name
            out[p.as_posix()] = verify(p, hashes[p.as_posix()])
    receipts = V5 / "audit-receipts.json"
    out[receipts.as_posix()] = verify(receipts, CFG["e05_receipts"])
    out[(V5 / "audit-plan.json").as_posix()] = verify(
        V5 / "audit-plan.json", read_json(receipts)["plan_sha256"]
    )
    check(read_json(V5 / "audit-plan.json")["lock_sha256"] == sha256(V5 / "lock.json"), "E05 lock")
    lock = read_json(V6 / "lock.json")
    check(
        lock["primary_k"] == 8
        and lock["selection_split"] == "dev-v2"
        and lock["bootstrap"] == CFG["bootstrap"],
        "E06 lock",
    )
    for name, h in read_json(V5 / "transfer-environment.json")["source"].items():
        if Path(name).name in (
            "e05_maps.py",
            "e04_methods.py",
            "e05_data.py",
            "weights.py",
            "ffdnet.py",
            "e03_engine.py",
            "e03_maps.py",
        ):
            p = source_file(Path(name).name)
            out[p.as_posix()] = verify(p, h)
    for p in [
        CONFIG,
        V5.parent / "HANDOFF.md",
        V6.parent / "HANDOFF.md",
        source_file("experiment_data.py"),
        source_file("e08_archive.py"),
        source_file("e08_metrics.py"),
        source_file("followup_e08.py"),
    ]:
        out[p.as_posix()] = sha256(p)
    return out


def registry():
    """Resolve selected methods and their aliases to archived prediction identifiers."""
    selection = read_json(V6 / "selected-by-k.json")
    reg = read_json(V6 / "method-registry.json")
    physical = {m["method"]: m for m in reg["methods"]}
    names = ["raw"]
    for model in CFG["models"]:
        names += [model + "/single", *(f"matched/{model}/k8/{s}" for s in CFG["solvers"][1:])]
    result = []
    for name in names:
        m = physical[reg["aliases"][name]]
        model, solver = m["model"], m["solver"]
        if name == "raw":
            check(model == "none" and solver == "raw" and m["step"] == 0, name)
        else:
            sel = selection[model]
            scalar = sel["per_k"]["8"]["scalar"]
            check(
                scalar["eligible"]
                and scalar["observations"] == 60
                and scalar["rho"] == CFG["centers"][model]
                and scalar["sigma_255"] == m["sigma_255"]
                and scalar["conditioning"] == m["conditioning"],
                name,
            )
            if solver == "single":
                check(m["method"] == sel["direct"]["method"] and m["step"] == 1, name)
            else:
                check(
                    name == f"matched/{model}/k8/{solver}"
                    and m["step"] == 8
                    and m["rho"] == scalar["rho"]
                    and m["alpha"] == (0 if solver == "scalar" else 0.9)
                    and m["permutation"] is None,
                    name,
                )
                if solver == "scalar":
                    check(scalar["method"] == m["method"], name)
        result.append(dict(m, alias=name, arm="raw" if name == "raw" else model + "/" + solver))
    check(len({m["method"] for m in result}) == len(result) == 33, "E08 roster")
    return result


def cases():
    """Match audit observations to their planned scenes, sample counts and repeats."""
    entries = read_json(V6 / "cases.json")[SPLIT]
    check(
        entries
        == [dict(e, run=archive_run_id(V6)) for e in read_json(V5 / "audit-plan.json")["entries"]],
        "E05/E06 cases",
    )
    for e in entries:
        guard(e)
    parents = sorted({e["parent"] for e in entries})
    check(
        len(entries) == 120
        and len(parents) == 20
        and {e["case"] for e in entries}
        == {f"{p}/{s:02d}spp-r{r}" for p in parents for s in (8, 32) for r in (1, 2, 3)},
        "Audit coverage",
    )
    family = {e["parent"]: e["family"] for e in entries}
    check(
        set(Counter(family.values()).values()) == {2}
        and all(e["family"] == family[e["parent"]] for e in entries),
        "Families",
    )
    return entries


def scene_inventory(entries):
    """Link each scene manifest to the verified render file checksums."""
    # Restrict the checksum lookup to the audit split before resolving any image paths.
    hashes = {r["path"]: r for r in read_rows(V5 / "checksums.csv") if r["split"] == SPLIT}
    scenes, seeds = {}, set()
    for e in entries:
        guard(e)
        parent = e["parent"]
        folder = DATA / parent
        if parent not in scenes:
            path = folder / "manifest.json"
            verify(path, e["manifest_sha256"])
            meta = read_json(path)
            check(
                meta["id"] == parent
                and meta["resolution"] == 256
                and meta["integrator"] == e["integrator"],
                parent,
            )
            files = {}
            for name, info in meta["files"].items():
                ledger = hashes[(folder / name).as_posix()]
                draws = info["seeds"]
                check(
                    draws == list(range(int(ledger["first_seed"]), int(ledger["last_seed"]) + 1))
                    and seeds.isdisjoint(draws)
                    and ledger["sha256"] == info["sha256"],
                    name,
                )
                seeds.update(draws)
                files[name] = dict(
                    sha256=info["sha256"], spp=info["spp"], first=draws[0], last=draws[-1]
                )
            check(len(files) == 8, parent)
            scenes[parent] = dict(
                manifest_sha256=e["manifest_sha256"],
                recipe_sha256=meta["recipe_sha256"],
                files=files,
            )
        scene = scenes[parent]
        check(scene["manifest_sha256"] == e["manifest_sha256"], parent)
        for n, r, h in [(e["spp"], e["repeat"], "input"), (0, 1, "ref_a"), (0, 2, "ref_b")]:
            f = scene["files"][filename(n, r)]
            check(e[h + "_sha256"] == f["sha256"] and f["spp"] == (n or e["reference_spp"]), parent)
    return scenes


def load(entry, scenes):
    """Read the noisy bundle and references for the validated scene and repeat."""
    guard(entry)
    p = entry["parent"]
    scene = scenes[p]
    verify(DATA / p / "manifest.json", scene["manifest_sha256"])
    meta = dict(
        id=p,
        split=SPLIT,
        manifest=f"{SPLIT}/{p}/manifest.json",
        files={k: v["sha256"] for k, v in scene["files"].items()},
    )
    return read_inputs(meta, entry["spp"], entry["repeat"], meta)


def ledger(entries, methods):
    """Index the E06 score ledger by observation and physical prediction."""
    cases_by_id = {e["case"]: e for e in entries}
    chosen = {m["method"]: m for m in methods}
    index = {}
    for row in read_rows(V6 / "per-case.csv.gz"):
        if row["split"] != SPLIT or row["method"] not in chosen:
            continue
        case = row["case"]
        e, m = cases_by_id[case], chosen[row["method"]]
        key = case, m["arm"], row["reference"]
        check(key not in index and row["reference"] in REFS and row["status"] == "ok", key)
        check(
            all(str(v) == row[k] for k, v in e.items()) and m["alias"] in row["aliases"].split("|"),
            key,
        )
        path = ROOT6 / m["model"] / "locked" / case / "arrays.npz"
        check(
            path.as_posix() == row["prediction"] and row["array"] == row["prediction_sha256"][:24],
            key,
        )
        for k, v in m.items():
            if k not in ("arm", "alias"):
                check(row[k] == ("" if v is None else str(v)), (key, k))
        index[key] = row
    check(len(index) == len(entries) * len(chosen) * len(REFS), "E06 score coverage")
    return index


def environment():
    """Capture software versions needed to interpret the archived calculations."""
    return {
        p: md.version(p)
        for p in ["numpy", "scipy", "opencv-python", "scikit-image", "pillow", "psutil", "torch"]
    }


def plan(start):
    """Bind inputs, methods and runtime limits to a reproducible scoring plan."""
    check(start.tzinfo is not None and 0 <= (utc() - start).total_seconds() < 6000, "Start time")
    check(not RUN.exists(), "Manifest already exists. Use the resume command.")
    hashes = sources()
    entries, methods = cases(), registry()
    scenes = scene_inventory(entries)
    rows = ledger(entries, methods)
    for m in methods:
        details = {
            (r["checkpoint"], r["training_seed"]) for (_, a, _), r in rows.items() if a == m["arm"]
        }
        check(len(details) == 1, m["arm"])
        m["checkpoint"], m["training_seed"] = details.pop()
    git_state = git("status", "--porcelain", "--branch", "-uall")
    files = [
        p
        for p in [
            CONFIG,
            ROADMAP,
            *Path(__file__).parent.glob("*.py"),
            *Path("tests/studies/bright_dark_errors").glob("test_*.py"),
        ]
    ]
    manifest = dict(
        run=ID,
        start_utc=start.isoformat(),
        planned_utc=utc().isoformat(),
        limit_seconds=7200,
        closeout_reserve=1200,
        revision=git("rev-parse", "HEAD"),
        command=sys.orig_argv,
        commands=["plan --start-utc " + start.isoformat(), "pilot", "score"],
        dirty_status=git_state.splitlines(),
        scoped_worktree={p.as_posix(): sha256(p) for p in files},
        concurrent_policy="E07 files excluded from hashing and execution. Roadmap snapshot only.",
        sources=hashes,
        config=CFG,
        expected=CFG["expected"],
        cases=entries,
        scenes=scenes,
        methods=methods,
        ledger_rows=len(rows),
        split=SPLIT,
        device="local CPU",
        python=sys.version,
        versions=environment(),
        platform=platform.platform(),
        cpu=platform.processor(),
        processors=os.cpu_count(),
        memory=psutil.virtual_memory().total,
        disk_free=shutil.disk_usage(".").free,
        threads={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        workers=1,
        precision="archived float32, E05 native maps, scores/targets/display float64",
        timings="Elapsed wall from task start. Per case includes hash checks, reading, maps and scoring. No inference.",
        pair_policy="20 parents, mean repeats then equal spp. Paired parent bootstrap as E06. No tuning.",
    )
    immutable(RUN, manifest)
    immutable(REPORT / "plan-sha256.json", {"run.json": sha256(RUN)})
    print(ID, sha256(RUN), "planned", len(rows), "scores", flush=True)


def read_plan():
    """Verify the saved plan and its method assignments before resuming."""
    verify(RUN, read_json(REPORT / "plan-sha256.json")["run.json"])
    data = read_json(RUN)
    check(
        data["run"] == ID and CFG == data["config"] and sources() == data["sources"], "Run changed"
    )
    check(data["cases"] == cases(), "Cases changed")
    for m, original in zip(data["methods"], registry(), strict=True):
        check(all(m[k] == v for k, v in original.items()), "Methods changed")
    return data
