"""Optional fixed development subset after a capacity interruption. No tuning or audit."""

import sys

from .e05_data import INPUTS, REPORT, ROOT, canonical, immutable, read_json, sha256
from .e05_design import CFG, transfer
from .e05_device import backend
from .e05_pilot import release_check
from .followup_e05 import run_stage
from .oidn import OIDN


def fixed():
    """Process fixed for E05 fixed using split-seeds.json, dataset.json."""
    release_check()
    plan = read_json(REPORT / "split-seeds.json")
    completed = read_json(ROOT / "dataset.json")
    assert completed["plan_sha256"] == canonical(plan)
    assert read_json(REPORT / "smoke-local.json")["receipts"] == sha256(
        REPORT / "smoke-local-receipts.json"
    )
    db = {r["id"]: r for r in completed["layouts"] if r["split"] == "dev-v2"}
    items = [
        (p, s, r)
        for p in plan["parents"]
        if p["split"] == "dev-v2" and p["id"] in db
        for s, r in INPUTS
    ]
    assert len(items) == len(db) * 6 and items
    stage = "fixed-" + str(len(db))
    models, path, details, setup = backend(CFG)
    env = read_json(REPORT / "smoke-environment.json")
    assert env["backend"] == details
    from pathlib import Path

    for p, h in env["source"].items():
        assert sha256(Path(p)) == h, p
    digest = immutable(
        REPORT / (stage + "-environment.json"),
        dict(
            base=sha256(REPORT / "smoke-environment.json"),
            command="python -u -m admmdenoising.e05_fixed",
            source=sha256(Path(__file__)),
            selection="none",
        ),
    )
    with OIDN(path, CFG["threads"]) as oidn:
        run_stage(stage, items, db, transfer()["methods"], (models, oidn, digest), save=True)


if __name__ == "__main__":
    fixed()
