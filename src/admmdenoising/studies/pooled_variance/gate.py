"""Persist a reviewed development-only scale decision. Never run on an incomplete pilot."""

import argparse
import csv
import shutil
from datetime import datetime, timezone

from .data import REPORT, ROOT, canonical, immutable, index, read_json, sha256
from .pilot import release_check


def approve(review):
    """Check completed development renders and review evidence before recording approval."""
    release_check()
    plan = read_json(REPORT / "split-seeds.json")
    done = index(plan)
    names = {p["id"] for p in plan["parents"] if p["split"] == "dev-v2"}
    assert len(names) == 10 and names <= done.keys()
    path = REPORT / "pilot"
    evidence = path / "pilot-coverage.csv"
    with evidence.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert names == {v["parent"] for v in rows}
    assert {v["family"] for v in rows} == set(plan["strata"]["dev-v2"])
    assert all(
        v["status"] in ("absent", "uncertain", "present") and (path / v["panel"]).is_file()
        for v in rows
    )
    assert all(v["status"] == "present" for v in rows if v["family"] == "glass")
    assert len(review.strip()) > 0
    with (path / "hdr-saturation.csv").open(encoding="utf-8") as f:
        keys = {
            (r["parent"], int(r["spp"]), int(r["repeat"]), r["reference"])
            for r in csv.DictReader(f)
        }
    # Compare the full Cartesian product so no missing budget, repeat or scoring reference can slip
    # through the pilot review.
    assert keys == {
        (p, s, j, t) for p in names for s in (8, 32) for j in (1, 2, 3) for t in ("mean", "A", "B")
    }
    budget = read_json(path / "cost.json")
    assert (
        budget["layouts"] == 10
        and shutil.disk_usage(".").free > budget["projected_total_render_bytes"]
    )
    proof = read_json(REPORT / "smoke-local.json")
    assert proof["receipts"] == sha256(REPORT / "smoke-local-receipts.json")
    dest = REPORT / "pilot-decision.json"
    stamp = read_json(dest)["utc"] if dest.exists() else datetime.now(timezone.utc).isoformat()
    decision = dict(
        scale=True,
        utc=stamp,
        review=review,
        plan=canonical(plan),
        budget=budget,
        manifests={p: done[p]["manifest_sha256"] for p in names},
        local_smoke=sha256(REPORT / "smoke-local.json"),
        evidence={p.name: sha256(p) for p in path.iterdir() if p.is_file()},
        unresolved=sorted(p for p in names if done[p]["unresolved"]),
    )
    print(immutable(dest, decision))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--review",
        required=True,
        help="Findings from the actual pilot panels, QA and clipping tables.",
    )
    approve(parser.parse_args().review)
