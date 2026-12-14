"""E13-only run contract. No imports of test readers or evaluation ledgers."""

import hashlib
import os
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    git,
    immutable,
    now,
    read_json,
    sha256,
    verify,
    write_json,
)
from admmdenoising.studies.intermediate_training.data import hashes as hashes
from admmdenoising.studies.intermediate_training.data import verify_files as verify_files

CONFIG = Path("configs/protocols/penalty_tuning.json")
CFG = read_json(CONFIG)
ID = os.environ.get("E13_RUN", CFG["id"])
check(ID.startswith("e13-") and Path(ID).name == ID, ID)
OUT = Path("report/followups/E13") / ID
WORK = Path("artifacts/training/followups/E13") / ID
ROAD = Path("report/EXPERIMENT_ROADMAP.md")
START = datetime.fromisoformat(os.environ.get("E13_START", CFG["start"])).timestamp()
DEV, TEST = "dev-v2", "test-v2"
SEEDS, REFS = CFG["seeds"], CFG["references"]
GRID, OLD, ORDER = CFG["centers"], CFG["old"], CFG["order"]
ARMS = {"S": "scalar", "F": "firefly", "P": "pooled"}
OLD_SETTINGS = ["O"] + [k + "@" + r for r in OLD for k in ARMS]
SETTINGS = ["O"] + [k + "@" + r for r in GRID for k in ARMS]
LOCK, ACCESS = OUT / "transfer-lock.json", OUT / "first-test-access.json"
check(
    len(GRID) == 13
    and GRID == sorted(set(OLD + ORDER), key=float)
    and all(str(float(x)) == x for x in GRID)
    and len(ORDER) == 10,
    "Grid",
)


def protocol():
    """Fingerprint the roadmap sections defining the penalty sweep."""
    text = ROAD.read_text(encoding="utf8")
    bounds = {
        "shared": ('<a id="final-protocol">', '<a id="e11">'),
        "E13": ('<a id="e13">', '<a id="e14">'),
        "transfer": ('<a id="transfer-rules">', '<a id="e11">'),
        "closeout": ('<a id="final-closeout">', "### Final results log"),
    }
    return {
        k: hashlib.sha256(text[text.index(a) : text.index(b)].encode()).hexdigest()
        for k, (a, b) in bounds.items()
    }


def checked_run():
    """Validate the stored development run and its execution prerequisites."""
    check(__debug__, "Assertions must be enabled")
    verify(OUT / "run.json", read_json(OUT / "run-sha256.json")["run"])
    r = read_json(OUT / "run.json")
    check(
        r["id"] == ID
        and r["config"] == CFG
        and r["protocol"] == protocol()
        and r["methods"] == SETTINGS
        and r["comparisons"] == CFG["comparisons"]
        and all(e["split"] == DEV for e in r["entries"]),
        "Run changed",
    )
    verify_files(r["sources"])
    return r


def plan():
    """Bind the development cases and source records before launching the grid."""
    from admmdenoising.studies.spatial_placement.dev import SUP, audit_sources

    stats = progress("initialization")
    entries, models, proof = audit_sources()
    check(proof["E09s"] == CFG["E09s"] and proof["registry"] == CFG["registry"], "E09 source")
    proof["ledgers"].update(
        hashes([SUP / r / "per-case.csv.gz" for r in OLD] + [SUP / "analysis/method-means.csv.gz"])
    )
    # Validate complete historical blocks before adding centers. Each prediction has scores against
    # both independent references and their mean.
    for r in OLD:
        checks = read_json(SUP / r / "checks.json")
        verify(SUP / (r + "-block.json"), checks["block"])
        verify(SUP / "inference.json", checks["stage"])
        check(
            checks["predictions"] == checks["unique_keys"] == 2160
            and checks["verified_reference_scores"] == 6480,
            r,
        )
        for name, h in checks["tables"].items():
            verify(SUP / r / name, h)
    if (OUT / "run.json").exists():
        r = checked_run()
        check(
            r["provenance"] == proof and r["entries"] == entries and r["models"] == models,
            "Source drift",
        )
        return r
    sources = hashes(
        [
            CONFIG,
            CONFIG.with_name("spatial_placement.json"),
            *[
                source_file(n + ".py")
                for n in (
                    "e12_cpu",
                    "e12_dev",
                    "e12_maps",
                    "e12_design",
                    "e13_dev",
                    "e13_cpu",
                    "e13_design",
                    "e09s_cpu",
                    "e09_eval",
                    "e09_models",
                    "e09_scores",
                    "e08_metrics",
                    "e05_maps",
                    "e03_engine",
                )
            ],
        ]
    )
    sources.update(read_json(SUP / "run.json")["sources"])
    r = dict(
        id=ID,
        utc=now(),
        start_epoch=START,
        config=CFG,
        protocol=protocol(),
        command=sys.orig_argv,
        revision=git("rev-parse", "HEAD"),
        status=git("status", "--short", "--branch").splitlines(),
        sources=sources,
        provenance=proof,
        entries=entries,
        models=models,
        methods=SETTINGS,
        comparisons=CFG["comparisons"],
        test_order="After verified lock only, sorted E10 Reader cases then training seeds",
        execution="Old grid, parity, 10 paired blocks, development checks and lock, fixed transfer. Pin later stage code separately.",
        python=sys.version,
        packages={
            k: version(k)
            for k in ("numpy", "scipy", "torch", "opencv-python", "matplotlib", "Pillow", "psutil")
        },
        hardware=[platform.processor(), platform.platform()],
        threads={
            k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        initial=stats,
    )
    immutable(OUT / "run-sha256.json", {"run": immutable(OUT / "run.json", r)})
    return checked_run()


def progress(label, n=0, total=5400, seconds=0.0, used=0, remaining=None):
    """Estimate processing rate and remaining work from completed jobs."""
    rate = n * 60 / seconds if n and seconds else 0.0
    eta = (total - n if remaining is None else remaining) / (rate or 100) + CFG["reserve_minutes"]
    disk = shutil.disk_usage(".")
    stats = dict(
        stage=label,
        utc=now(),
        elapsed_min=round((time.time() - START) / 60, 2),
        coverage=f"{n}/{total}",
        predictions_min=round(rate, 2),
        written_GB=round(used / 1e9, 3),
        free_GB=round(disk.free / 1e9, 2),
        used_GB=round(disk.used / 1e9, 2),
        finish_with_reserve=(datetime.now(timezone.utc) + timedelta(minutes=eta)).isoformat(),
        reserve_min=CFG["reserve_minutes"],
    )
    print(stats, flush=True)
    return stats


def guarded(fn):
    """Record the command and traceback for failed sweep jobs before raising again."""
    try:
        fn()
    except BaseException:
        path = OUT / "failures.json"
        rows = read_json(path) if path.exists() else []
        rows.append(dict(utc=now(), command=sys.orig_argv, error=traceback.format_exc()))
        write_json(path, rows)
        raise
