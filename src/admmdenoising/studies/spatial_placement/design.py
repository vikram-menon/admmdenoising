"""E12 fixed comparisons, integrity checks and split boundary. No test reader imports."""

import hashlib
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    immutable,
    now,
    read_json,
    sha256,
    verify,
    write_json,
)
from admmdenoising.studies.intermediate_training.data import hashes as hashes
from admmdenoising.studies.intermediate_training.data import verify_files as verify_files

CONFIG = Path("configs/protocols/spatial_placement.json")
CFG = read_json(CONFIG)
ID = os.environ.get("E12_RUN", CFG["id"])
check(ID.startswith("e12-") and Path(ID).name == ID, ID)
OUT = Path("report/followups/E12") / ID
WORK = Path("artifacts/training/followups/E12") / ID
ROAD = Path("report/EXPERIMENT_ROADMAP.md")
START = datetime.fromisoformat(CFG["start"]).timestamp()
DEV, TEST = "dev-v2", "test-v2"
GROUPS = ("spatial", "uniform")
SEEDS = CFG["seeds"]
REFS = CFG["references"]
IMAGE = ["brightness", "variance", "gradient", "absolute", "R"]
NATIVE = IMAGE + ["flat"]
RANK = ["rank-" + x for x in NATIVE]
REPS = {
    "shift": [f"shift-{y}-{x}" for y, x in CFG["shifts"]],
    "shuffle": [f"shuffle-{s}" for s in CFG["map_seeds"]],
    "smooth": [f"smooth-{s}" for s in CFG["map_seeds"]],
}
PLACED = REPS["shuffle"] + REPS["shift"] + ["flip"] + REPS["smooth"]
HIST = PLACED + RANK
BASE = ["O", "S", "F", "P"]
BLOCKS = {
    "A": {"spatial": BASE + PLACED, "uniform": BASE},
    "B": {"spatial": NATIVE + RANK, "uniform": NATIVE},
    "C": CFG["test_roles"],
}
ROLES = {DEV: {g: BLOCKS["A"][g] + BLOCKS["B"][g] for g in GROUPS}, TEST: BLOCKS["C"]}
XFER = CFG["test_contrasts"]
LOCK = OUT / "transfer-lock.json"
ACCESS = OUT / "first-test-access.json"


def comparisons(split):
    """Return comparisons for E12 design."""
    if split == TEST:
        return XFER
    check(split == DEV, split)
    pairs = []

    def add(g, a, b):
        """Append an entry for E12 design."""
        if [g, a, b] not in pairs:
            pairs.append([g, a, b])

    for k in ["shift", "shuffle", "flip", "smooth"]:
        add("spatial", "P", k)
        add("spatial", k, "S")
    for k in PLACED:
        add("spatial", "P", k)
        add("spatial", k, "S")
    add("uniform", "flat", "R")
    for g in GROUPS:
        for k in IMAGE:
            add(g, "flat", k)
            add(g, "P", k)
        for k in NATIVE + ["P", "F"]:
            add(g, k, "S")
        add(g, "P", "flat")
        add(g, "P", "F")
    for k in RANK:
        add("spatial", "P", k)
    check(all(x in pairs for x in XFER), "Matched development contrasts")
    return pairs


def protocol():
    # No live status rows, closeout log or other experiment results in the pins.
    """Return protocol for E12 design."""
    text = ROAD.read_text(encoding="utf8")
    bounds = {
        "shared": ('<a id="final-protocol">', '<a id="e11">'),
        "E12": ('<a id="e12">', '<a id="e13">'),
        "transfer": ('<a id="transfer-rules">', '<a id="e11">'),
        "closeout": ('<a id="final-closeout">', "### Final results log"),
    }
    return {
        k: hashlib.sha256(text[text.index(a) : text.index(b)].encode()).hexdigest()
        for k, (a, b) in bounds.items()
    }


def checked_run():
    """Return checked run for E12 design using run.json, run-sha256.json."""
    check(__debug__, "Assertions must be enabled")
    verify(OUT / "run.json", read_json(OUT / "run-sha256.json")["run"])
    r = read_json(OUT / "run.json")
    check(
        r["id"] == ID
        and r["config"] == CFG
        and r["protocol"] == protocol()
        and r["methods"] == ROLES
        and r["comparisons"] == {s: comparisons(s) for s in ROLES},
        "Run changed",
    )
    verify_files(r["sources"])
    return r


def check_roles(roles, contrasts):
    """Independent literal reconstruction of the six contrasts and nine transfer roles."""
    expected = [
        ("spatial", "P", "shift-64-64"),
        ("spatial", "P", "shuffle-12026"),
        ("uniform", "flat", "R"),
        ("uniform", "P", "R"),
        ("uniform", "P", "flat"),
        ("spatial", "P", "R"),
    ]
    check([tuple(t) for t in contrasts] == expected, "Unexpected transfer comparisons")
    reconstructed = {(g, k) for g, a, b in expected for k in (a, b, "O")}
    check(
        set(roles) == set(GROUPS)
        and sum(map(len, roles.values())) == 9
        and {(g, k) for g, ks in roles.items() for k in ks} == reconstructed,
        "Unlisted transfer job",
    )
    return sorted(reconstructed)


def transfer_spec(run):
    """Return id, split, protocol, config, run_sha256 and related fields for E12 design."""
    allowed = check_roles(run["methods"][TEST], run["comparisons"][TEST])
    return dict(
        id=ID,
        split=TEST,
        protocol=run["protocol"],
        config=sha256(CONFIG),
        run_sha256=sha256(OUT / "run.json"),
        models=run["models"],
        seeds=SEEDS,
        numeric={
            k: CFG[k]
            for k in (
                "sigma_255",
                "hdr",
                "rho",
                "K",
                "alpha_C",
                "alpha_W",
                "precision",
                "update",
                "distribution",
                "tie_seed",
                "tolerance",
            )
        },
        maps=CFG["map_definitions"],
        roles=ROLES[TEST],
        contrasts=XFER,
        reuse=CFG["reuse"],
        expected=CFG["expected"][TEST],
        E10_plan=CFG["E10_plan"],
        selection=CFG["selection"],
        verification_only=CFG["parity_only"],
        distinct_settings=len(allowed),
        configurations=[
            dict(
                conditioning=g,
                arm=k,
                step=1 if k == "O" else 8,
                rho=None if k == "O" else 0.5,
                training_seed=s,
            )
            for g in GROUPS
            for k in ROLES[TEST][g]
            for s in SEEDS
        ],
    )


def validate_lock(lock, spec):
    """Validate lock for E12 design."""
    check(lock["spec"] == spec, "Changed transfer manifest")
    jobs = [
        (j["conditioning"], j["arm"], j["training_seed"], j["step"], j["rho"])
        for j in lock["spec"]["configurations"]
    ]
    wanted = [
        (g, k, s, 1 if k == "O" else 8, None if k == "O" else 0.5)
        for g, k in check_roles(spec["roles"], spec["contrasts"])
        for s in [62026, 62027, 62028]
    ]
    check(len(jobs) == 27 and sorted(jobs) == sorted(wanted), "Unlisted, duplicate or missing fit")
    check(
        lock["development"] and lock["selection_sha256"] == canonical(spec["configurations"]),
        "No freeze",
    )
    verify_files(lock["development"])
    verify_files(lock["code"])


def gate(record=False):
    """Check the frozen development decisions and the recorded test access order."""
    check(
        LOCK.is_file() and LOCK.with_suffix(".sha256").is_file(),
        "Test access before verified freeze",
    )
    h = verify(LOCK, LOCK.with_suffix(".sha256").read_text().strip())
    lock = read_json(LOCK)
    validate_lock(lock, transfer_spec(checked_run()))
    check(
        lock["development"].get((OUT / DEV / "verification.json").as_posix())
        == sha256(OUT / DEV / "verification.json")
        and read_json(OUT / DEV / "verification.json")["complete"],
        "Missing verified development evidence",
    )
    if record and not ACCESS.exists():
        immutable(ACCESS, dict(utc=now(), lock=h, run=ID, command=sys.orig_argv))
    access = read_json(ACCESS)
    check(
        access["lock"] == h and access["run"] == ID and access["utc"] > lock["utc"], "Access order"
    )
    return h


def progress(label, n=0, total=7200, seconds=0.0, used=0, remaining=None):
    """Return progress for E12 design using timedelta."""
    rate = n * 60 / seconds if n and seconds else 0.0
    eta = (total - n if remaining is None else remaining) / (rate or 100) + CFG["reserve_minutes"]
    stats = dict(
        stage=label,
        utc=now(),
        elapsed_min=round((time.time() - START) / 60, 2),
        coverage=f"{n}/{total}",
        predictions_min=round(rate, 2),
        written_GB=round(used / 1e9, 3),
        free_GB=round(shutil.disk_usage(".").free / 1e9, 2),
        finish_with_reserve=(datetime.now(timezone.utc) + timedelta(minutes=eta)).isoformat(),
        reserve_min=CFG["reserve_minutes"],
    )
    print(stats, flush=True)
    return stats


def guarded(fn):
    """Record failure details in the current run directory before propagating an exception."""
    try:
        fn()
    except BaseException:
        path = OUT / "failures.json"
        rows = read_json(path) if path.exists() else []
        rows.append(dict(utc=now(), command=sys.orig_argv, error=traceback.format_exc()))
        write_json(path, rows)
        raise
