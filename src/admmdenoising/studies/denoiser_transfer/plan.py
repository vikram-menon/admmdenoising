"""E06 inventory, stable configuration IDs and case boundaries."""

import csv
import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import git as git
from admmdenoising.core.experiment_data import now as now
from admmdenoising.studies.pooled_variance.data import ART as PRIOR
from admmdenoising.studies.pooled_variance.data import (
    INPUTS,
    ROOT,
    canonical,
    filename,
    immutable,
    read_inputs,
    read_json,
    sha256,
    write_json,
)
from admmdenoising.studies.pooled_variance.data import REPORT as PREV
from admmdenoising.studies.pooled_variance.metrics import save_csv

CONFIG = Path("configs/protocols/denoiser_transfer.json")
CFG = read_json(CONFIG)
ID = CFG["id"]
REPORT = Path("results/records/denoiser_transfer")
BASE = Path("artifacts/training/followups/E06")
ART = BASE / ID
DEV, AUDIT = "dev-v2", "audit-v2"
OIDNS = ("oidn", "oidn-rgb")
LOCAL = tuple(m for m in CFG["roster"] if m in CFG["sigma_255"] and m != "optix")
FULL = [
    ("scalar", None),
    ("firefly", None),
    ("pooled", None),
    ("flat", None),
    *(("pool-shuffled", s) for s in CFG["shuffles"]),
    ("fire-shuffled", 12026),
]


def require(path, check):
    """Require the expected file and SHA-256 digest before reuse."""
    assert path.is_file() and sha256(path) == check, path
    return check


def versions():
    """Record backend versions that affect prediction reproducibility."""
    return {
        n: md.version(n)
        for n in (
            "numpy",
            "scipy",
            "torch",
            "onnxruntime-directml",
            "onnx",
            "bm3d",
            "PyWavelets",
            "Pillow",
            "psutil",
        )
    }


def methods(model, sigma, ks, centers, variations=FULL):
    """Expand model, step, penalty and placement choices into stable method records."""
    from admmdenoising.studies.pooled_variance.design import config

    mode = {"oidn-rgb": "rgb", "bm3d": "uniform", "drunet": "uniform", "optix": "guides"}.get(model)
    return [
        config(model, w, k, rho, sigma, None, seed, mode)
        for rho in centers
        for w, seed in variations
        for k in ks
    ]


def single(m, s):
    """Describe the one-call baseline without an ADMM penalty."""
    return methods(m, s, [1], [None], [("single", None)])[0]


def grid(m, s, centers):
    """Build the registered solver grid for one conditioning level."""
    return methods(m, s, CFG["grid_k"], centers, [(w, None) for w in CFG["grid_weights"]])


def pilot(m):
    """Choose the small set of calls needed to exercise a backend before the sweep."""
    s = None if m in (*OIDNS, "optix") else 15
    ks = [2, 8] + ([3, 12] if m in OIDNS else [])
    return [
        single(m, s),
        *methods(m, s, ks, [0.5]),
        *methods(m, s, [2, 8], [1], [("scalar", None)]),
    ]


def is_pilot(e):
    """Recognize the designated pilot scene, budget and repeat."""
    return e["parent"] in CFG["pilot"] and e["repeat"] == CFG["pilot_repeat"] and e["split"] == DEV


@lru_cache(None)
def database():
    """Read the dataset index used to resolve planned cases."""
    db = read_json(ROOT / "dataset.json")
    return {e["id"]: e for e in db["layouts"] if e["split"] in CFG["splits"]}


def load(e):
    """Restrict render access to the development and audit splits."""
    if e["split"] not in (DEV, AUDIT):
        raise ValueError("E06 split forbidden")
    # The audit split becomes readable only after the development decision is frozen.
    if e["split"] == AUDIT:
        verify_lock()
    row = database()[e["parent"]]
    assert row["split"] == e["split"] and row["manifest_sha256"] == e["manifest_sha256"]
    return read_inputs(row, e["spp"], e["repeat"], row)


@lru_cache(None)
def verify_lock():
    """Check the recorded lock digest before exposing the audit configuration."""
    digest = read_json(REPORT / "lock-sha256.json")["lock.json"]
    require(REPORT / "lock.json", digest)
    doc = read_json(REPORT / "lock.json")
    for key, h in doc["hashes"].items():
        require(REPORT / key, h)
    assert doc["selection_split"] == DEV and doc["primary_k"] == 8
    return doc


def cases(split):
    """Enumerate the approved observations for a single split."""
    assert split in (DEV, AUDIT)
    data = read_json(REPORT / "cases.json")[split]
    assert len(data) == CFG["splits"][split] and all(e["split"] == split for e in data)
    return data


def check_e05():
    """Reconcile inherited selections and backend files with the E05 run."""
    handoff = Path(CFG["e05_handoff"])
    hashes = {handoff.as_posix(): sha256(handoff)}
    for item, h in re.findall(
        r"\| (.*?) \| .([0-9a-f]{64}). \|",
        handoff.read_text(encoding="utf8").split("## Frozen SHA-256 records")[-1],
    ):
        path = (
            ROOT / "dataset.json"
            if item.startswith("Local")
            else handoff.parent / item.split("](")[-1].rstrip(")")
        )
        hashes[path.as_posix()] = require(path, h)
    assert len(hashes) == 15, len(hashes)
    prev = read_json(PREV / "transfer-environment.json")
    checks = read_json(PREV / "audit-inputs.json")
    for p, h in prev["source"].items():
        require(Path(p), h)
    for p, k in (
        (PREV / "dataset-audit.json", "inventory_sha256"),
        (PREV / "lock.json", "development_lock"),
        (PREV / "transfer-environment.json", "environment_sha256"),
        (ROOT / "dataset.json", "dataset_sha256"),
    ):
        hashes[p.as_posix()] = require(p, checks[k])
    for p, h in prev["backend"]["linked"].items():
        require(Path(p), h)
    for asset in prev["backend"]["assets"].values():
        require(Path(asset["path"]), asset["sha256"])
        for p, h in asset.get("dlls", {}).items():
            require(Path(p), h)
    for graph in prev["backend"]["directml"]["exports"].values():
        require(Path(graph["path"]), graph["sha256"])
    assert (
        prev["backend"]["threads"] == CFG["threads"]
        and prev["backend"]["gpu"]["name"] == CFG["gpu"]
    )
    import torch

    assert str(torch.__version__) == prev["torch"]
    assert (
        all(versions()[k] == prev[k] for k in ("numpy", "scipy")) and prev["python"] == sys.version
    )
    v = read_json(PREV / "verification.json")
    hashes["coverage"] = require(PREV / "coverage.json", v["coverage"])
    hashes["method-registry"] = require(
        PREV / "method-registry.json",
        read_json(PREV / "coverage.json")["hashes"]["method-registry.json"],
    )
    assert read_json(PREV / "selection.json")["registry"] == read_json(
        PREV / "method-registry.json"
    )
    assert checks["development_lock"] == read_json(PREV / "audit-plan.json")["lock_sha256"]
    return hashes, prev["backend"]


def inventory():
    """Verify current render files against the original split and seed records."""
    plan = read_json(PREV / "split-seeds.json")
    db = read_json(ROOT / "dataset.json")
    assert canonical(plan) == db["plan_sha256"]
    assert Counter(v["split"] for v in db["layouts"]) == plan["config"]["expected"]
    assert [r for r in db["layouts"] if r["split"] == DEV] == read_json(
        PREV / "development-dataset.json"
    )["layouts"]
    assert {x["id"]: x for x in db["layouts"] if x["split"] == "test-v2"} == read_json(
        PREV / "reserved-manifest.json"
    )
    assert len(set(r["id"] for r in db["layouts"])) == len(plan["parents"]) == 90
    with (PREV / "checksums.csv").open(newline="") as f:
        ledger = {r["path"]: r for r in csv.DictReader(f)}
    assert len(ledger) == 810
    seeds = set()
    seen = Counter()
    total = 0
    for e in db["layouts"]:
        folder = ROOT / e["split"] / e["id"]
        for name, h in dict(e["files"], **{"manifest.json": e["manifest_sha256"]}).items():
            p = folder / name
            r = ledger.pop(p.as_posix())
            assert r["sha256"] == h and int(r["bytes"]) == p.stat().st_size
            total += int(r["bytes"])
            if r["first_seed"]:
                group = set(range(int(r["first_seed"]), int(r["last_seed"]) + 1))
                assert seeds.isdisjoint(group)
                seeds.update(group)
            # Only hash the eligible files. No train or test image is opened.
            if e["split"] in CFG["splits"]:
                require(p, h)
                seen[e["split"]] += 1
    meta = read_json(PREV / "dataset-audit.json")
    assert not ledger and total == meta["verified_bytes"] and len(seeds) == meta["seeds_consumed"]
    assert seen == {DEV: 90, AUDIT: 180}
    items = {}
    for stage, split in (("development", DEV), ("audit", AUDIT)):
        entries = read_json(PREV / (stage + "-plan.json"))["entries"]
        assert len(entries) == len({e["case"] for e in entries}) == CFG["splits"][split]
        for e in entries:
            v = database()[e["parent"]]
            assert (
                e["split"] == v["split"] == split
                and e["family"] == v["family"]
                and not e["unresolved"]
            )
            assert (e["spp"], e["repeat"]) in INPUTS and e["resolution"] == 256
            assert e["manifest_sha256"] == v["manifest_sha256"]
            for k, n, r in (("input", e["spp"], e["repeat"]), ("ref_a", 0, 1), ("ref_b", 0, 2)):
                assert e[k + "_sha256"] == v["files"][filename(n, r)]
            e["run"] = ID
        items[split] = entries
    immutable(REPORT / "cases.json", items)
    return dict(
        layouts=90,
        ledger_and_sizes=810,
        bytes=total,
        sha256_recomputed=seen,
        seeds=len(seeds),
        sealed="train and test metadata and sizes only",
        cases=sha256(REPORT / "cases.json"),
    )


def prepare():
    """Freeze input and backend identities or validate a previously prepared run."""
    import psutil

    assert __debug__
    if (REPORT / "run.json").exists():
        return check_run()
    old, backend = check_e05()
    artifacts = {p.name: sha256(p) for p in (BASE / "drunet_color.pth", BASE / "example.png")}
    assert artifacts == {
        "drunet_color.pth": CFG["drunet_sha256"],
        "example.png": CFG["example_sha256"],
    }
    from admmdenoising.studies.pooled_variance.device import dxgi_names

    assert dxgi_names() == backend["gpu"]["dxgi"]
    versions_now = versions()
    assert versions_now["bm3d"] == "3.0.9"
    libs = {
        p.as_posix(): sha256(p)
        for p in (BASE / "bm309").rglob("*")
        if p.suffix in (".so", ".py", ".pyd", ".mat")
    }
    paths = [
        Path(p)
        for p in git("ls-files", "--modified", "--others", "--exclude-standard").splitlines()
    ]
    dirty = {p.as_posix(): sha256(p) for p in paths if p.is_file()}
    plan = dict(
        run=ID,
        utc=now(),
        revision=git("rev-parse", "HEAD"),
        dirty=dirty,
        config=CFG,
        command="python -u -m admmdenoising.studies.denoiser_transfer.plan",
        argv=sys.argv,
        scripts="Subsequent stages have separate versioned plans and receipts.",
        previous=old,
        inventory=inventory(),
        python=sys.version,
        platform=platform.platform(),
        versions=versions_now,
        backend=backend,
        local_files=artifacts,
        bm3d_files=libs,
        processors=os.cpu_count(),
        cpu=platform.processor(),
        memory=psutil.virtual_memory().total,
        disk_free=shutil.disk_usage(".").free,
        precision="FP32 adapters/solve, FP64 metrics and BM3D color transform with FP32 native returns",
        timing="Setup separate. Shared prefixes debited through K. Maps, preprocessing, D and solver wall. No scoring, IO, render or end-to-end claims.",
        expected=dict(
            pilot_per_adapter=4,
            dev=60,
            audit=120,
            direct_sigmas=CFG["sigma_255"],
            grid_per_input=90,
            one_boundary_per_side=9,
            matched_with_direct=31,
            extra_per_oidn=20,
            refs=["mean", "A", "B"],
            full_counts="deduplicate in lock",
        ),
        grid_policy="D strength first, scalar center per K. Independent winners secondary. No flat or shuffle tuning.",
        seed_plan=sha256(PREV / "split-seeds.json"),
        input_policy="E05 read_inputs. Samples and noisy AOVs only to D/W. Targets only in scorer. No audits before lock.",
    )
    immutable(REPORT / "run.json", plan)
    print(ID, plan["inventory"], sha256(REPORT / "run.json"), flush=True)


@lru_cache(None)
def check_run():
    """Reject a resumed run if the configuration, software or recorded inputs changed."""
    plan = read_json(REPORT / "run.json")
    assert __debug__ and plan["config"] == CFG and plan["versions"] == versions()
    require(REPORT / "cases.json", plan["inventory"]["cases"])
    require(ROOT / "dataset.json", plan["previous"][(ROOT / "dataset.json").as_posix()])
    for p, h in plan["bm3d_files"].items():
        require(Path(p), h)
    for p, h in plan["local_files"].items():
        require(BASE / p, h)
    return plan


if __name__ == "__main__":
    prepare()
