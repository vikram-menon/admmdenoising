"""Run-local, split-specific E09 reader, preparation and provenance."""

import csv
import gzip
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import git as git
from admmdenoising.core.experiment_data import now as now
from admmdenoising.core.weights import penalty_map, sample_scores
from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.data import (
    canonical,
    filename,
    immutable,
    read_json,
    seeds,
    sha256,
    validate_bundle,
    write_json,
)

CONFIG = Path("configs/protocols/intermediate_training.json")
CFG = read_json(CONFIG)
ID = CFG["id"]
ROOT = Path("data/renders/v2")
REPORT = Path("results/records/intermediate_training")
ART = Path("artifacts/training/followups/E09") / ID
CORPUS = ART / "corpus"
SRC = Path("src/admmdenoising")
WEIGHTS = Path("artifacts/dependencies/ffdnet_color.pth")
SETTINGS = Path("configs/pilot/frozen_ffdnet.json")
V5 = Path("results/records/pooled_variance")
V6 = Path("results/records/denoiser_transfer")
V8 = Path("report/followups/E08/e08-20261212-audit")
RUN = REPORT / "run.json"
START = datetime.fromisoformat(CFG["start"]).timestamp()


def check(ok, why):
    """Reject an inconsistent experiment record and include the reason in the error."""
    if not ok:
        raise ValueError(why)


def resources():
    """Report the clock and storage available to the current training stage."""
    return dict(
        utc=now(),
        remaining_seconds=START + CFG["limit_seconds"] - time.time(),
        free_bytes=shutil.disk_usage(".").free,
    )


def budget():
    """Check the remaining time and available storage against the run budget."""
    r = resources()
    check(r["remaining_seconds"] > CFG["reserve_seconds"] and r["free_bytes"] > 3e9, r)
    return r


def verify(p, expected):
    """Check the file digest against the locked value before reading it."""
    check(sha256(p) == expected, f"Changed file {p}")
    return expected


def digest(a):
    """Hash the contiguous array bytes independently of the file container."""
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def read_rows(p):
    """Stream named columns from the archived evidence."""
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def stage(name, files, **values):
    """Record each independent implementation before starting its work."""
    p = REPORT / (name + "-plan.json")
    policy = dict(run=sha256(RUN), code={str(f.as_posix()): sha256(f) for f in files}, **values)
    if p.exists():
        check(read_json(p)["policy"] == policy, f"Stage changed: {p}")
    else:
        immutable(p, dict(policy=policy, command=sys.orig_argv, **budget()))
    return sha256(p)


def plan():
    """Freeze the authorized training and development inventory with its file digests."""
    from admmdenoising.models.ffdnet import PRETRAINED_SHA256

    check(__debug__ and not RUN.exists(), "Use a fresh run or resume the prepared one")
    settings = read_json(SETTINGS)["ffdnet"]
    check(
        (
            settings["sigma_255"],
            settings["knee"],
            settings["fixed"]["ffdnet_white"],
            settings["rho"],
            settings["maps"][0],
        )
        == (15, 0.12, 4, 1, ["firefly", 0.9]),
        "Historical settings",
    )
    fixed = {
        ROOT / "dataset.json": CFG["dataset_sha256"],
        V5 / "split-seeds.json": CFG["split_sha256"],
        V5 / "checksums.csv": CFG["inventory_sha256"],
        V6 / "closeout.json": CFG["e06_closeout"],
        source_file("e08_metrics.py"): CFG["e08_metrics"],
        WEIGHTS: PRETRAINED_SHA256,
    }
    verified = {p.as_posix(): verify(p, h) for p, h in fixed.items()}
    d, split = read_json(ROOT / "dataset.json"), read_json(V5 / "split-seeds.json")
    check(d["plan_sha256"] == canonical(split), "Plan checksum")
    names = {r["id"]: (r["parent"], r["split"]) for r in split["parents"]}
    check(
        len(names) == len(d["layouts"]) == len(set(p for p, _ in names.values())) == 90, "Parents"
    )
    check(names == {r["id"]: (r["parent"], r["split"]) for r in d["layouts"]}, "Membership")
    # Only use the split metadata of unrequested parents to prove disjointness.
    allowed = [r for r in d["layouts"] if r["split"] in ("train-v2", "dev-v2")]
    check(Counter(r["split"] for r in allowed) == {"train-v2": 40, "dev-v2": 10}, "Sizes")
    by_id = {r["id"]: r for r in split["parents"]}
    ledger = {
        r["path"]: r
        for r in read_rows(V5 / "checksums.csv")
        if r["split"] in ("train-v2", "dev-v2")
    }
    check(len(ledger) == 450, "Inventory")
    entries, draws = [], set()
    for r in sorted(allowed, key=lambda r: r["id"]):
        p, s = r["id"], r["split"]
        folder = ROOT / s / p
        m = folder / "manifest.json"
        check(p == r["parent"] and Path(p).name == p and not r["unresolved"], p)
        check(
            r["manifest"] == f"{s}/{p}/manifest.json"
            and ledger[m.as_posix()]["sha256"] == r["manifest_sha256"],
            p,
        )
        verify(m, r["manifest_sha256"])
        manifest = read_json(m)
        check(
            manifest["recipe_sha256"] == canonical(by_id[p])
            and manifest["resolution"] == 256
            and manifest["id"] == p
            and len(r["files"]) == 8,
            p,
        )
        for spp, rep in [(n, i) for n in (8, 32) for i in (1, 2, 3)] + [(0, 1), (0, 2)]:
            fn = filename(spp, rep)
            info = manifest["files"][fn]
            row = ledger[(folder / fn).as_posix()]
            seq = seeds(by_id[p], spp, rep, r["reference_spp"])
            check(
                info["sha256"] == r["files"][fn] == row["sha256"]
                and seq == info["seeds"]
                and draws.isdisjoint(seq)
                and row["split"] == s,
                fn,
            )
            draws.update(seq)
            if spp:
                entries.append(
                    dict(
                        case=f"{p}/{spp:02d}spp-r{rep}",
                        family=r["family"],
                        parent=p,
                        split=s,
                        spp=spp,
                        repeat=rep,
                        first_seed=seq[0],
                        last_seed=seq[-1],
                        manifest_sha256=r["manifest_sha256"],
                        input_sha256=r["files"][fn],
                        ref_a_sha256=r["files"]["reference-1.npz"],
                        ref_b_sha256=r["files"]["reference-2.npz"],
                        reference_spp=r["reference_spp"],
                        resolution=256,
                        integrator=r["integrator"],
                    )
                )
    check(len(entries) == len({e["case"] for e in entries}) == 300, "Cases")
    code = [
        CONFIG,
        SETTINGS,
        Path("configs/pilot/full_frame_training.json"),
        *(
            source_file(f + ".py")
            for f in ("e09_data", "ffdnet", "solver", "experiment_data", "weights", "e05_data")
        ),
    ]
    status = git("status", "--short", "--branch")
    immutable(
        RUN,
        dict(
            run=ID,
            config=CFG,
            expected=CFG["expected"],
            command=sys.orig_argv,
            revision=git("rev-parse", "HEAD"),
            dirty_status=status.splitlines(),
            concurrent_policy="E07 excluded from hashing, import, tests, jobs and stage plans. Shared roadmap snapshot only.",
            roadmap_sha256=sha256(Path("report/EXPERIMENT_ROADMAP.md")),
            sources={p.as_posix(): sha256(p) for p in code},
            inputs=verified,
            entries=entries,
            membership=canonical(names),
            unique_allowed_seeds=len(draws),
            splits={
                s: canonical([e for e in entries if e["split"] == s])
                for s in ("train-v2", "dev-v2")
            },
            machine=platform.platform(),
            cpu=platform.processor(),
            python=sys.version,
            packages={
                k: metadata.version(k)
                for k in ("numpy", "torch", "scipy", "opencv-python", "psutil")
            },
            torch_threads=CFG["local_threads"],
            threads={
                k: os.environ.get(k)
                for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
            pipeline="Local CPU corpus, isolated Colab paired training, local inference and E08 scoring. Separate stage manifests.",
            precision="float32 models and solver. Float64 target means rounded once to float32 for training. Float64 scoring.",
            timings="Wall from task start including transfers and checks. Per-stage elapsed seconds and per-step diagnostics.",
            training="train-v2 only. Same interleaved observation and variant draws in all four arms. No selection.",
            exclusions="audit-v2 and test-v2 excluded. No images outside train-v2 and dev-v2.",
            **budget(),
        ),
    )
    immutable(REPORT / "run-sha256.json", {"run.json": sha256(RUN)})
    print(ID, len(entries), len(draws), resources())


def run():
    """Check the saved run digest before returning its configuration."""
    verify(RUN, read_json(REPORT / "run-sha256.json")["run.json"])
    r = read_json(RUN)
    check(__debug__ and r["config"] == CFG, "Run config")
    for k, v in {**r["sources"], **r["inputs"]}.items():
        verify(Path(k), v)
    return r


def entries(split):
    """Select verified observations belonging to the requested training or development split."""
    check(split in ("train-v2", "dev-v2"), "Split excluded")
    return [e for e in run()["entries"] if e["split"] == split]


def load(e, split, ref=0):
    """Enforce split membership and verify the selected input or reference bundle."""
    check(
        split in ("train-v2", "dev-v2") and split == e["split"] and ref in (0, 1, 2), "Split guard"
    )
    p = e["parent"]
    check(p == Path(p).name and e["case"] == f"{p}/{e['spp']:02d}spp-r{e['repeat']}", "Case")
    folder = ROOT / split / p
    verify(folder / "manifest.json", e["manifest_sha256"])
    n = 0 if ref else e["spp"]
    file = folder / filename(n, ref or e["repeat"])
    verify(file, e[("input", "ref_a", "ref_b")[ref] + "_sha256"])
    with np.load(file, allow_pickle=False) as z:
        a = dict(z)
    validate_bundle(a, n)
    return a["beauty"].astype(float) if ref else a


def targets(e, split):
    """Keep both independent targets alongside their mean for sensitivity checks."""
    a, b = (load(e, split, r) for r in (1, 2))
    check(not np.array_equal(a, b), "Independent targets")
    return {"mean": (a + b) / 2, "A": a, "B": b}


def maps(bundle):
    """Derive teacher weights and spatial conditioning from the same dominance scores."""
    from admmdenoising.models.ffdnet import spatial_sigma

    score = sample_scores(
        bundle["samples"], bundle["normal"], bundle["depth"], bundle["albedo"], 0.01
    )["firefly"]
    w = penalty_map(score, 1, 0.9)
    return w, spatial_sigma(w, 1, 15 / 255)


def atomic_npy(p, a):
    """Publish a NumPy array and return its corpus-relative path, size and digest."""
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        check(np.array_equal(np.load(p, allow_pickle=False), a), p)
    else:
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, a, allow_pickle=False)
        tmp.replace(p)
    return dict(file=p.relative_to(CORPUS).as_posix(), sha256=sha256(p), bytes=p.stat().st_size)


def prepare(pilot):
    """Cache the teacher's raw and intermediate inputs with per-case completion records."""
    import torch

    from admmdenoising.core.solver import solve
    from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform, load_pretrained

    torch.set_num_threads(CFG["local_threads"])
    torch.use_deterministic_algorithms(True)
    rows = entries("train-v2")
    check(len(rows) == 240, "Training only")
    if not pilot:
        verify(REPORT / "corpus-pilot.json", read_json(REPORT / "pilot-receipt.json")["sha256"])
    model = load_pretrained(WEIGHTS, "cpu").to(memory_format=torch.channels_last)
    fn = FFDNetDenoiser(model, HDRTransform(0.12, 4), 15 / 255)
    data, refs = [], {}
    for i, e in enumerate(rows):
        if pilot and i not in (0, 3):
            continue
        if i % 6 == 0:
            budget()
        p = e["parent"]
        if p not in refs:
            t = targets(e, "train-v2")["mean"].astype("f")
            refs[p] = dict(
                **atomic_npy(CORPUS / p / "target.npy", t), A=e["ref_a_sha256"], B=e["ref_b_sha256"]
            )
        receipt = CORPUS / e["case"] / "receipt.json"
        if receipt.exists():
            info = read_json(receipt)
            check(info["entry"] == e and info["run_sha256"] == sha256(RUN), e["case"])
            for a in info["arrays"].values():
                verify(CORPUS / a["file"], a["sha256"])
        else:
            start = time.perf_counter()
            bundle = load(e, "train-v2")
            raw = bundle["beauty"]
            w, c = maps(bundle)
            images = {"y": raw, "C": c}

            def capture(step, x):
                """Keep the inputs to teacher calls three and seven for the mixed training arm."""
                if step in (3, 7):
                    images[str(step)] = x

            before = time.perf_counter()
            # Capture x + u before denoising. Training on the returned image would instead present
            # the student with an already filtered prediction.
            out = solve(raw, w, fn, 7, observe_input=capture)
            end = time.perf_counter()
            check(
                all(np.isfinite(a).all() for a in images.values())
                and len(images) == 4
                and all(not np.array_equal(images[s], raw) for s in ("3", "7")),
                e["case"],
            )
            check(out.image.min() >= 0 and out.image.max() <= 4.00001, "HDR range")
            arrays = {k: atomic_npy(receipt.parent / (k + ".npy"), v) for k, v in images.items()}
            info = dict(
                entry=e,
                run_sha256=sha256(RUN),
                arrays=arrays,
                weight_sha256=digest(w),
                ranges={k: [float(v.min()), float(v.max())] for k, v in images.items()},
                traces=[vars(t) for t in out.history],
                prep_seconds=before - start,
                solve_seconds=end - before,
                elapsed=time.perf_counter() - start,
            )
            immutable(receipt, info)
        data.append(info)
        if pilot or (i + 1) % 24 == 0:
            print(now(), i + 1, e["case"], info["elapsed"], resources(), flush=True)
    if pilot:
        sec = sum(r["elapsed"] for r in data) / 2
        p = REPORT / "corpus-pilot.json"
        immutable(
            p,
            dict(
                cases=data,
                projected_corpus_sec=sec * 240,
                expected_dev_solver_sec=12240 * sum(r["solve_seconds"] for r in data) / 14,
                **budget(),
            ),
        )
        immutable(REPORT / "pilot-receipt.json", dict(sha256=sha256(p)))
    else:
        full = dict(
            run_sha256=sha256(RUN),
            inputs=data,
            targets=refs,
            config=CFG,
            split="train-v2",
            pretrained_sha256=sha256(WEIGHTS),
            exclusions=[],
            steps=["y", "3", "7"],
        )
        check(len(data) == 240 and len(refs) == 40, "Corpus sizes")
        immutable(CORPUS / "corpus.json", full)
        immutable(REPORT / "corpus.json", full)
        verify(CORPUS / "corpus.json", sha256(REPORT / "corpus.json"))
        print("Corpus", sha256(REPORT / "corpus.json"), resources())


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    if action == "plan":
        plan()
    elif action in ("pilot", "prepare"):
        prepare(action == "pilot")
    else:
        raise ValueError(action)


def hashes(files):
    """Index file digests by portable relative path in deterministic order."""
    return {p.as_posix(): sha256(p) for p in sorted(files)}


def verify_files(index):
    """Reject an input whose digest differs from the evidence index."""
    for p, h in index.items():
        verify(Path(p), h)


def close(errors, k, x, y):
    """Require agreement within 1e-9 and retain the worst error for each metric."""
    v = abs(float(x) - float(y))
    check(v <= 1e-9, (k, x, y))
    errors[k] = max(errors[k], v)
