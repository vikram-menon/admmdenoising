"""Bind the supplementary run to the original E09 archive and verify dev-v2 only."""

import os
import platform
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import psutil
import torch

from admmdenoising.paths import source_file

from .data import (
    CFG,
    ROOT,
    check,
    digest,
    entries,
    git,
    immutable,
    load,
    read_json,
    read_rows,
    sha256,
    targets,
    verify,
)
from .eval import PRED, read_case
from .models import ARMS, PAIRS, identity, verified_pair
from .sweep_design import CONFIG, ID, OUT, PLAN, REFS, REPORT, SEEDS, WORK, budget, original


def settings():
    """Configure the local runtime before comparing it with the recorded environment."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(PLAN["threads"])
    import cv2

    cv2.setNumThreads(1)
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def archived(tag, e, ledgers):
    """Load the original prediction arrays with their plan and checkpoint identities."""
    rec = ledgers[tag]
    verify(PRED / tag / e["case"] / "receipt.json", rec["receipts"][e["case"]])
    return read_case(tag, e, rec["inference"], rec["checkpoint"], arrays=True)[:2]


def check_history():
    """Reconstruct the original development comparisons as a preflight check."""
    rows = list(read_rows(original("artifact-metrics.csv.gz")))
    check(
        len(rows) == 6480
        and len({(r["method"], r["case"], r["training_seed"], r["reference"]) for r in rows})
        == len(rows),
        "Historical score keys",
    )
    fields = ["q", "rgb_rmse", "dim_rmse", "new_pos", "psnr_db", "ssim"]

    def stats(name, seeds=SEEDS):
        """Reduce the requested method over the specified training seeds."""
        sub = [
            r
            for r in rows
            if r["method"] == name and int(r["training_seed"]) in seeds and r["reference"] == "mean"
        ]
        check(len(sub) == 60 * len(seeds) and all(r["split"] == "dev-v2" for r in sub), name)
        return {
            # Each frame contributes one count after averaging across fits. Restore the total over
            # 60 frames for new errors only.
            k: float(np.mean([float(r[k]) for r in sub])) * (60 if k == "new_pos" else 1)
            for k in fields
        }

    mixed = [stats("mixed-spatial/" + m) for m in ("single", "firefly")]

    def gain(x, y):
        """Calculate normalized error reduction relative to the first result."""
        return 100 * (1 - y["q"] / x["q"])

    def direct(seeds):
        """Compare the raw-only direct models for the same seeds."""
        return gain(*(stats("raw-only-" + a + "/single", seeds) for a in ARMS))

    g = gain(*mixed)
    change = {k: 100 * (mixed[1][k] / mixed[0][k] - 1) for k in fields}
    interaction = g - gain(*(stats("raw-only-spatial/" + m) for m in ("single", "firefly")))
    loo = {str(s): direct([t for t in SEEDS if t != s]) for s in SEEDS}
    summaries = {
        r["method"]: r
        for r in read_rows(original("summary.csv"))
        if r["training_seed"] == "mean" and r["spp"] == "both" and r["reference"] == "mean"
    }
    for item, key in zip(mixed, ("single", "firefly"), strict=True):
        check(
            all(abs(item[k] - float(summaries["mixed-spatial/" + key][k])) < 1e-10 for k in fields),
            key,
        )
    check(
        [round(x, 2) for x in [g, change["rgb_rmse"], interaction, direct(SEEDS)]]
        == [0.25, 1.57, -6.94, 11.90]
        and loo["62027"] < 0
        and all(change[k] < 0 for k in ("psnr_db", "ssim")),
        (change, loo, interaction),
    )
    return dict(
        raw_spatial_gain=direct(SEEDS),
        raw_spatial_gain_without=loo,
        mixed_spatial_once=mixed[0],
        mixed_spatial_firefly=mixed[1],
        percent_change=change,
        mixed_spatial_gain=g,
        spatial_interaction_pp=interaction,
    )


def main():
    """Verify the inherited corpus, code and predictions before authorizing the sweep."""
    settings()
    check(__debug__ and torch.version.cuda is None, "Use the original CPU PyTorch environment")
    check(
        all(
            CFG[k] == PLAN[k]
            for k in (
                "arms",
                "distributions",
                "seeds",
                "spp",
                "repeats",
                "references",
                "K",
                "knee",
                "white",
                "sigma_255",
                "draws",
                "bootstrap_seed",
                "tie",
            )
        ),
        "Configuration changed",
    )
    check(
        CFG["rho"] == 1
        and CFG["alpha_c"] == CFG["alpha_w"] == PLAN["alpha_C"] == PLAN["alpha_W"] == 0.9,
        "C/W policy",
    )
    hdr = read_json(original("inference-plan.json"))["policy"]["code"]
    for k, v in hdr.items():
        verify(Path(k), v)
    previous = [
        original(f)
        for f in (
            "run.json",
            "model-registry.json",
            "checkpoint-index.json",
            "per-case.csv.gz",
            "artifact-metrics.csv.gz",
            "training-verification.json",
            "verification.json",
            "coverage.json",
            "inference-plan.json",
            "training-pilot.json",
            "training-interactions.csv",
            "scalar-identity.csv",
            *[tag + ".json" for tag in PAIRS],
        )
    ]
    verify(REPORT / "model-registry.json", PLAN["model_registry"])
    registry = read_json(REPORT / "model-registry.json")
    check(
        registry["checkpoint_index"] == sha256(REPORT / "checkpoint-index.json")
        and registry["evaluation_split"] == "dev-v2",
        "Registry",
    )
    models = {m["id"]: m for m in registry["models"]}
    check(len(models) == len({m["model_sha256"] for m in models.values()}) == 12, "Model count")
    dev = entries("dev-v2")
    parents = sorted(set(e["parent"] for e in dev))
    check(
        len(parents) == 10
        and [(e["parent"], e["spp"], e["repeat"]) for e in dev]
        == list(product(parents, (8, 32), (1, 2, 3)))
        and len(set(e["case"] for e in dev)) == 60,
        "Cartesian dev",
    )
    sources = [CONFIG, Path("tests/studies/intermediate_training/test_sweep.py")] + [
        source_file(s + ".py")
        for s in (
            "e09s_design",
            "e09s_preflight",
            "e09_data",
            "e09_stats",
            "e05_data",
            "e03_maps",
            "experiment_data",
        )
    ]
    record = dict(
        run=ID,
        config=PLAN,
        command=sys.orig_argv,
        revision=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        machine=platform.platform(),
        cpu=platform.processor(),
        physical=psutil.cpu_count(False),
        logical=psutil.cpu_count(),
        available=psutil.virtual_memory().available,
        packages={
            k: version(k)
            for k in (
                "torch",
                "numpy",
                "scipy",
                "opencv-python",
                "psutil",
                "scikit-image",
                "matplotlib",
            )
        },
        python=sys.version,
        backend="deterministic float32 channels_last PyTorch CPU. E08 float64 scoring.",
        threads={
            k: os.environ.get(k)
            for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        precision="Original E09 direct call and seven additional denoiser calls per prediction. No gradients.",
        exclusion="dev-v2 only. E07 excluded from imports, process management, hashes and Git operations.",
        training="Mixed training used rho=1 (raw, step 3, step 7). Non-unit evaluation tests transfer.",
        timing="Wall from request. Separate worker CPU process time. Per-step logical timing includes reused first call.",
        entries=dev,
        models=models,
        original={p.as_posix(): sha256(p) for p in previous},
        sources={**hdr, **{p.as_posix(): sha256(p) for p in sources}},
        dirty_scope="Only supplement sources recorded by content. Separate stage locks before inference and analysis.",
        roadmap=sha256(Path("report/EXPERIMENT_ROADMAP.md")),
    )
    run = OUT / "run.json"
    if not run.exists():
        immutable(run, dict(**record, **budget()))
    else:
        old = read_json(run)
        check(all(old[k] == v for k, v in record.items() if k != "available"), "Run changed")
    WORK.mkdir(parents=True, exist_ok=True)
    history = check_history()
    print(history, flush=True)
    ledgers = {tag: read_json(REPORT / (tag + ".json")) for tag in PAIRS}
    for tag in PAIRS:
        d, s = identity(tag)
        for a in ARMS:
            m = models[tag + "-" + a]
            check(
                m["status"] == "verified"
                and m["update"] == 1000
                and m["training_seed"] == s
                and m["distribution"] == d
                and m["conditioning"] == a
                and m["state_path"] == ["state", "model", a]
                and (m["sigma_255"], m["white"], m["knee"]) == (15, 4, 0.12),
                tag,
            )
            verify(Path(m["checkpoint"]), m["checkpoint_sha256"])
        obj, info = verified_pair(tag)
        check(
            ledgers[tag]["inference"] == sha256(REPORT / "inference-plan.json")
            and ledgers[tag]["checkpoint"] == info["sha256"]
            and all(
                models[tag + "-" + a]["model_sha256"] == info["model"][a]
                and models[tag + "-" + a]["checkpoint_sha256"] == info["sha256"]
                for a in ARMS
            ),
            tag,
        )
        print("Verified", tag, flush=True)
    assets = {}
    for i, e in enumerate(dev):
        bundle = load(e, "dev-v2")
        refs = targets(e, "dev-v2")
        y = digest(bundle["beauty"])
        hashes = {r: digest(t) for r, t in refs.items()}
        assets[e["case"]] = dict(raw=y, references=hashes)
        for tag in PAIRS:
            rec, images = archived(tag, e, ledgers)
            check(
                rec["target_sha256"] == hashes
                and all(m["input_digest"] == y for m in rec["predictions"].values())
                and len(images) == 6,
                e["case"],
            )
        if i % 12 == 0:
            print(i, e["case"], budget(), flush=True)
    immutable(
        OUT / "preflight.json",
        dict(
            run=sha256(run),
            history=history,
            cases=assets,
            archived_predictions=2160,
            checkpoints=6,
            arms=12,
            dev_files=90,
            **budget(),
        ),
    )
    print("Preflight passed", budget())


if __name__ == "__main__":
    main()
