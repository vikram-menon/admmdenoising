"""E10-only dataset boundary. No test pixels without an accepted, independently hashed lock."""

import csv
import gzip
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path as P

import numpy as np

from admmdenoising.core.experiment_data import git as git
from admmdenoising.core.experiment_data import now as now
from admmdenoising.core.experiment_data import read_json as read
from admmdenoising.core.experiment_data import sha256
from admmdenoising.paths import archive_run_id, recorded_file, source_file
from admmdenoising.studies.pooled_variance.data import (
    INPUTS,
    ROOT,
    canonical,
    filename,
    seeds,
    validate_bundle,
)

if not __debug__:
    raise RuntimeError("Assertions must be enabled for E10")
CONFIG = P("configs/protocols/held_out_test.json")
C = read(CONFIG)
RUN = C["run"]
ART = P("artifacts/training/followups/E10") / RUN
REP = P("results/records/held_out_test")
SRC = P("src/admmdenoising")
V5, V6, V7, V8, E09_RECORDS = [
    P("results/records/pooled_variance"),
    P("results/records/denoiser_transfer"),
    P("results/records/rendering_cost"),
    P("results/records/bright_dark_errors"),
    P("results/records/intermediate_training"),
]
PLAN = REP / "analysis-plan.json"
RUNFILE = REP / "run.json"
TEST, AUDIT, DEV = "test-v2", "audit-v2", "dev-v2"
SEEDS = C["training_seeds"]
REFS = C["references"]
LOCK_SHA = REP / "analysis-plan.sha256"
LIMIT = datetime.fromisoformat(C["compute_end_utc"]).timestamp()


def state():
    """Report time and disk capacity left for evaluation."""
    return dict(
        utc=now(), remaining_work_s=LIMIT - time.time(), free_bytes=shutil.disk_usage(".").free
    )


def check(p, h):
    """Require the recorded SHA-256 digest before a file can enter evaluation."""
    assert sha256(recorded_file(P(p))) == h, f"SHA-256 mismatch at {p}"
    return h


def checked(hashes):
    """Verify each file and return its digest under a portable path."""
    return {P(p).as_posix(): check(p, h) for p, h in hashes.items()}


def digest(x):
    """Hash array contents in contiguous order regardless of the original view."""
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def hashes(paths):
    """Index the SHA-256 digest of each input by relative path."""
    return {p.as_posix(): sha256(p) for p in sorted(set(paths))}


def write(p, obj, replace=False):
    """Persist a JSON record under the requested replacement policy and return its digest."""
    p.parent.mkdir(parents=True, exist_ok=True)
    b = (
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode()
    if p.exists() and not replace:
        assert p.read_bytes() == b, f"Immutable record changed {p}"
    else:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(b)
        tmp.replace(p)
    return sha256(p)


def rows(p):
    """Stream CSV rows from either plain or gzip-compressed evidence."""
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def table(p, values):
    """Write a nonempty table using the first record's schema."""
    values = list(values)
    assert values, p
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    with (gzip.open if p.suffix == ".gz" else open)(temp, "wt", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(k for v in values for k in v)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(values)
    temp.replace(p)


def metadata():
    """Only read the E05 index, recipe, per-layout JSON and file ledgers. Never NPZs here."""
    plan = read(V5 / "split-seeds.json")
    index = read(ROOT / "dataset.json")
    assert canonical(plan) == index["plan_sha256"]
    by = {r["id"]: r for r in plan["parents"]}
    test = [r for r in plan["parents"] if r["split"] == TEST]
    assert dict(count=20, sha256=canonical(test)) == read(V5 / "reserved-plan.json")
    assert len(by) == len(index["layouts"]) == 90
    assert Counter(r["split"] for r in by.values()) == C["splits"]
    for k in ("id", "parent", "geometry", "asset_sha256"):
        assert len({r[k] for r in by.values()}) == 90
    assert set(plan["v1_geometry"].values()).isdisjoint(r["geometry"] for r in by.values())
    reserved = read(V5 / "reserved-manifest.json")
    assert reserved == {r["id"]: r for r in index["layouts"] if r["split"] == TEST}
    assert set(reserved) == {r["id"] for r in test}
    ledger = {r["path"]: r for r in rows(V5 / "checksums.csv")}
    assert len(ledger) == 810
    draws = set()
    cases = []
    for r in sorted(index["layouts"], key=lambda z: z["id"]):
        name, s = r["id"], r["split"]
        spec = by[name]
        assert (
            name == P(name).name == r["parent"] == spec["parent"] and spec["family"] == r["family"]
        )
        assert spec["split"] == s and not r["unresolved"] and len(r["files"]) == 8
        folder = ROOT / s / name
        path = folder / "manifest.json"
        assert r["manifest"] == f"{s}/{name}/manifest.json"
        assert ledger[path.as_posix()]["sha256"] == check(path, r["manifest_sha256"])
        m = read(path)
        assert (m["recipe_sha256"], m["id"], m["resolution"]) == (canonical(spec), name, 256)
        for spp, rep in INPUTS + [(0, 1), (0, 2)]:
            fn = filename(spp, rep)
            file = m["files"][fn]
            seq = seeds(spec, spp, rep, r["reference_spp"])
            row = ledger[(folder / fn).as_posix()]
            assert file["seeds"] == seq and draws.isdisjoint(seq) and len(seq) == len(set(seq))
            draws.update(seq)
            assert (
                row["split"] == s and row["parent"] == name and int(row["bytes"]) == file["bytes"]
            )
            assert r["files"][fn] == file["sha256"] == row["sha256"]
            if spp:
                cases.append(
                    dict(
                        split=s,
                        parent=name,
                        layout=name,
                        family=r["family"],
                        dataset="v2",
                        resolution=256,
                        spp=spp,
                        repeat=rep,
                        case=f"{name}/{spp:02d}spp-r{rep}",
                        integrator=r["integrator"],
                        input_sha256=file["sha256"],
                        manifest_sha256=r["manifest_sha256"],
                        first_seed=seq[0],
                        last_seed=seq[-1],
                        ref_a_sha256=r["files"]["reference-1.npz"],
                        ref_b_sha256=r["files"]["reference-2.npz"],
                        reference_spp=r["reference_spp"],
                    )
                )
    assert len(draws) == 22960 and len({e["case"] for e in cases}) == 540
    assert max(draws) < C["timing"]["native_seed_start"]
    for s in (AUDIT, TEST):
        assert sorted(Counter(e["family"] for e in cases if e["split"] == s).values()) == [12] * 10
    return cases


def init():
    """Freeze the evaluation inventory, method registry and source fingerprints."""
    assert not RUNFILE.exists()
    verified = checked(C["pins"])
    cases = metadata()
    import onnxruntime as ort

    from admmdenoising.studies.pooled_variance.device import dxgi_names

    prior = read(V6 / "run.json")
    backend = prior["backend"]
    assert dxgi_names() == backend["gpu"]["dxgi"]
    deps = checked(prior["bm3d_files"])
    for k in ("frozen", "1k-spatial", "1k-uniform", "oidn"):
        asset = backend["assets"][k]
        deps.update(checked({asset["path"]: asset["sha256"]}))
    deps.update(checked(backend["assets"]["oidn"]["dlls"]))
    deps.update(checked({g["path"]: g["sha256"] for g in backend["directml"]["exports"].values()}))
    deps.update(
        checked(
            {
                P(ort.__file__).parent / "capi" / n: h
                for n, h in backend["directml"]["runtime_sha256"].items()
            }
        )
    )
    dr = P("artifacts/training/followups/E06")
    g = dr / archive_run_id(V6) / "drunet.json"
    assert read(g)["checkpoint"] == prior["local_files"]["drunet_color.pth"]
    deps.update(
        checked(
            {
                dr / "drunet_color.pth": read(g)["checkpoint"],
                g.with_suffix(".onnx"): read(g)["sha256"],
            }
        )
    )
    reg = read(E09_RECORDS / "model-registry.json")
    deps.update(checked({P(m["checkpoint"]): m["checkpoint_sha256"] for m in reg["models"]}))
    check(E09_RECORDS / "checkpoint-index.json", reg["checkpoint_index"])
    assert len(reg["models"]) == len({m["model_sha256"] for m in reg["models"]}) == 12
    assert {
        (m["distribution"] + "-" + m["conditioning"], m["training_seed"], m["update"])
        for m in reg["models"]
    } == {(k, s, 1000) for k in C["groups"] for s in SEEDS}
    for seed in SEEDS:
        assert len({m["draw_sha256"] for m in reg["models"] if m["training_seed"] == seed}) == 1
    assert all(m["corpus_sha256"] == sha256(E09_RECORDS / "corpus.json") for m in reg["models"])
    assert set(read(E09_RECORDS / "corpus.json")["targets"]) == {
        e["parent"] for e in cases if e["split"] == "train-v2"
    }
    assert {(e["split"], e["case"]) for e in read(E09_RECORDS / "run.json")["entries"]} == {
        (e["split"], e["case"]) for e in cases if e["split"] in ("train-v2", DEV)
    }
    lock = read(V6 / "lock.json")
    assert lock["selection_split"] == DEV and lock["scoring_split"] == AUDIT
    for n in ("method-registry.json", "cases.json"):
        check(V6 / n, lock["hashes"][n])
    assert set(read(V6 / "cases.json")) == {DEV, AUDIT}
    for d, k in ((V6, "sha256"), (E09_RECORDS, "hashes")):
        path = d / "per-case.csv.gz"
        verified[path.as_posix()] = check(path, read(d / "closeout.json")[k][path.as_posix()])
    verified.update(
        checked(
            {
                V7 / "design.json": read(V7 / "execution-plan.json")["design_sha256"],
                source_file("e07_worker.py"): read(V7 / "execution-plan.json")["worker_sha256"],
            }
        )
    )
    paths = [
        CONFIG,
        *(SRC.rglob("*.py")),
        *[p for p in P("scripts").glob("*e10*.py")],
        P("report/EXPERIMENT_ROADMAP.md"),
    ]
    dirty = git("status", "--porcelain", "-uall").splitlines()
    extras = [P(x[3:]) for x in dirty if P(x[3:]).is_file()]
    ART.mkdir(parents=True, exist_ok=True)
    value = dict(
        run=RUN,
        config=C,
        cases=cases,
        provenance=verified,
        dependencies=deps,
        sources=hashes(paths),
        command=sys.orig_argv,
        revision=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        dirty=dirty,
        dirty_hashes=hashes(extras),
        machine=platform.platform(),
        cpu=platform.processor(),
        cpu_count=os.cpu_count(),
        gpu=backend["gpu"],
        python=sys.version,
        packages={
            k: md.version(k)
            for k in (
                "torch",
                "numpy",
                "scipy",
                "matplotlib",
                "onnxruntime-directml",
                "bm3d",
                "opencv-python",
            )
        },
        threads={
            k: os.environ.get(k)
            for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        input_policy="Read-only metadata for all 90 parents. Dev selection from sealed prior scores and archived predictions. Audit dry run then gated test. No reference transfer.",
        expected="120 observations per split, 37 distinct arrays plus one if d selects a separate alias. Test replay 540.",
        timing="All setup and verification charged. Only synchronized T4 measurements support speed comparisons.",
        split_history=dict(
            accepted_unique_seeds=22960,
            distinct_geometry=90,
            typed_unique=read(V5 / "parent-checks.json")["typed_unique"],
            reserved_parents=20,
            earlier_runs=[
                archive_run_id(V5),
                archive_run_id(V6),
                archive_run_id(V7),
                archive_run_id(V8),
                archive_run_id(E09_RECORDS),
            ],
        ),
        **state(),
    )
    write(REP / "run-sha256.json", {"run.json": write(RUNFILE, value)})
    print("Metadata and assets verified", len(deps), value["split_history"], state(), flush=True)


def run():
    """Load the run record only after checking its digest and configuration."""
    check(RUNFILE, read(REP / "run-sha256.json")["run.json"])
    v = read(RUNFILE)
    assert v["config"] == C
    return v


def locked():
    """Verify the analysis plan and its prerequisites before enabling test access."""
    h = LOCK_SHA.read_text().split()[0]
    check(PLAN, h)
    p = read(PLAN)
    assert p["run_sha256"] == sha256(RUNFILE) and p["config"] == C and p["all_gates_passed"] is True
    assert (
        all(p["gates"].values())
        and p["gates"]
        and p["audit_sha256"] == sha256(REP / AUDIT / "verification.json")
    )
    assert p["test_cases"] == [e for e in run()["cases"] if e["split"] == TEST]
    checked(p["frozen_files"])
    return h


class Reader:
    """The split and exact case dictionary are fixed at construction. Validate bytes before decompression."""

    def __init__(self, split):
        """Bind a unique case index to one split and require the test lock when applicable."""
        assert split in (AUDIT, TEST, DEV)
        # Check the lock at the reader boundary so even a caller
        # that bypasses the CLI must supply a frozen test plan.
        self.lock = locked() if split == TEST else None
        self.split = split
        self.cases = [e for e in run()["cases"] if e["split"] == split]
        self.by_case = {e["case"]: e.copy() for e in self.cases}
        assert len(self.cases) == len(self.by_case) == C["splits"][split] * 6

    def load(self, e, ref=0):
        """Check case membership and file digests before reading render channels."""
        assert e["split"] == self.split and self.by_case[e["case"]] == e and ref in (0, 1, 2)
        if self.split == TEST:
            assert self.lock and check(PLAN, self.lock) == LOCK_SHA.read_text().split()[0]
        folder = ROOT / self.split / e["parent"]
        check(folder / "manifest.json", e["manifest_sha256"])
        n = 0 if ref else e["spp"]
        path = folder / filename(n, ref or e["repeat"])
        check(path, e[("input", "ref_a", "ref_b")[ref] + "_sha256"])
        with np.load(path, allow_pickle=False) as f:
            b = dict(f)
        validate_bundle(b, n)
        return b["beauty"].astype(float) if ref else b

    def targets(self, e):
        """Retain both reference streams and their mean for paired scoring."""
        a, b = self.load(e, 1), self.load(e, 2)
        assert not np.array_equal(a, b)
        return dict(mean=(a + b) / 2, A=a, B=b)


if __name__ == "__main__":
    init()
