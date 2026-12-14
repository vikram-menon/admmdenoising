"""One-way transition from a complete, verified development run to a fixed test allowlist."""

import sys

from admmdenoising.studies.intermediate_training.data import (
    check,
    immutable,
    now,
    read_json,
    read_rows,
    sha256,
    verify,
)

from .design import (
    ACCESS,
    CFG,
    CONFIG,
    DEV,
    ID,
    LOCK,
    OUT,
    SEEDS,
    TEST,
    checked_run,
    guarded,
    hashes,
    progress,
    verify_files,
)
from .roles import independently_check, plan_roles
from .select import independent

FOLDER = OUT / DEV
CHOICES = FOLDER / "selection.json"


def spec(run, s, p):
    """Build the test allowlist from the two development-selected penalties."""
    return dict(
        id=ID,
        split=TEST,
        protocol=run["protocol"],
        config=sha256(CONFIG),
        run_sha256=sha256(OUT / "run.json"),
        models={m: v for m, v in run["models"].items() if v["conditioning"] == "spatial"},
        seeds=SEEDS,
        numeric={
            k: CFG[k]
            for k in (
                "sigma_255",
                "hdr",
                "K",
                "alpha_C",
                "alpha_W",
                "precision",
                "update",
                "distribution",
                "conditioning",
                "tolerance",
            )
        },
        maps=CFG["maps"],
        reuse=CFG["reuse"],
        selection=CFG["selection"],
        E10_plan=CFG["E10_plan"],
        verification_only=CFG["verification_only"],
        test=plan_roles(s, p),
        population="All 20 E10 test-v2 parents, 8 and 32 spp, repeats 1-3, sorted E10 cases",
        references=CFG["references"],
        pairs_per_reference=360,
        estimate_minutes=[15, 25],
    )


def evidence():
    """Retrieve the verified scalar and pooled choices and supporting evidence."""
    proof = read_json(FOLDER / "verification.json")
    check(proof["complete"] and proof["split"] == DEV, "Development verification missing")
    verify_files(proof["files"])
    verify_files(proof["code"])
    # Reconstruct choices from case scores before sealing them. A self-consistent selection file
    # alone does not establish which settings won.
    verified = independent(read_rows(FOLDER / "per-case.csv.gz"), read_json(CHOICES))
    check(verified == proof["independent_selection"], "Unverified selection")
    dense = verified["full"]["dense"]
    return dense["S"], dense["P"], proof


def check_manifest(lock, run):
    """Rebuild the expected transfer specification and compare it with the lock."""
    s, p, proof = evidence()
    check(lock["spec"] == spec(run, s, p), "Changed transfer manifest")
    independently_check(lock["spec"]["test"], s, p)
    check(
        lock["utc"] >= proof["utc"]
        and lock["selection_sha256"] == sha256(CHOICES)
        and lock["development"] == {**proof["files"], **hashes([FOLDER / "verification.json"])}
        and lock["code"] == {**proof["code"], **run["sources"]},
        "Missing development evidence",
    )
    verify_files(lock["development"])
    verify_files(lock["code"])


def require_digest(lock_path):
    """Check the lock file against its separate digest."""
    sign = lock_path.with_suffix(".sha256")
    check(lock_path.is_file() and sign.is_file(), "Test access before verified freeze")
    return verify(lock_path, sign.read_text(encoding="utf8").strip())


def gate(record=False):
    """Validate the frozen plan and optionally record first access."""
    h = require_digest(LOCK)
    lock = read_json(LOCK)
    check_manifest(lock, checked_run())
    if record and not ACCESS.exists():
        immutable(ACCESS, dict(utc=now(), lock=h, run=ID, command=sys.orig_argv))
    check(ACCESS.is_file(), "Unlogged test access")
    access = read_json(ACCESS)
    check(
        access["lock"] == h and access["run"] == ID and access["utc"] > lock["utc"], "Access order"
    )
    return h


def freeze():
    """Bind the final development evidence to an immutable transfer plan."""
    run = checked_run()
    s, p, proof = evidence()
    if not LOCK.exists():
        check(
            not ACCESS.exists() and not LOCK.with_suffix(".sha256").exists(),
            "Cannot replace a freeze",
        )
        value = dict(
            utc=now(),
            command=sys.orig_argv,
            spec=spec(run, s, p),
            selection_sha256=sha256(CHOICES),
            development={**proof["files"], **hashes([FOLDER / "verification.json"])},
            code={**proof["code"], **run["sources"]},
        )
        check_manifest(value, run)
        h = immutable(LOCK, value)
        with LOCK.with_suffix(".sha256").open("x", encoding="utf8") as f:
            f.write(h + "\n")
    h = require_digest(LOCK)
    check_manifest(read_json(LOCK), run)
    if ACCESS.exists():
        gate()
    remaining = read_json(LOCK)["spec"]["test"]["expected"]
    print("Frozen", s, p, h, remaining, flush=True)
    progress(
        "development freeze",
        5400,
        5400,
        sum(read_json(FOLDER / (b + "-block.json"))["elapsed_s"] for b in CFG["order"]),
        sum(read_json(FOLDER / (b + "-block.json"))["bytes"] for b in CFG["order"]),
        remaining["without_E11"]["new"],
    )


def main():
    """Create or verify the transfer lock before held-out evaluation."""
    (action,) = sys.argv[1:]
    check(action in ("freeze", "open", "check"), action)
    if action == "freeze":
        freeze()
    elif action == "open":
        print("First access authorized and logged", gate(record=True))
    else:
        print("Transfer evidence verified", gate())


if __name__ == "__main__":
    guarded(main)
