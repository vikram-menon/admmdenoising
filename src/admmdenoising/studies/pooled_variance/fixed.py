"""Optional fixed development subset after a capacity interruption. No tuning or audit."""

import sys

from admmdenoising.models.oidn import OIDN

from .data import INPUTS, REPORT, ROOT, canonical, immutable, read_json, sha256
from .design import CFG, transfer
from .device import backend
from .pilot import release_check
from .run import run_stage


def fixed():
    """Bind a smaller development-only run to the verified pilot and fixed settings."""
    release_check()
    plan = read_json(REPORT / "split-seeds.json")
    completed = read_json(ROOT / "dataset.json")
    assert completed["plan_sha256"] == canonical(plan)
    assert read_json(REPORT / "smoke-local.json")["receipts"] == sha256(
        REPORT / "smoke-local-receipts.json"
    )
    # Only complete development layouts enter this fallback. Each must still contribute both
    # budgets and all three repeats.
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
            command="python -u -m admmdenoising.studies.pooled_variance.fixed",
            source=sha256(Path(__file__)),
            selection="none",
        ),
    )
    with OIDN(path, CFG["threads"]) as oidn:
        run_stage(stage, items, db, transfer()["methods"], (models, oidn, digest), save=True)


if __name__ == "__main__":
    fixed()
