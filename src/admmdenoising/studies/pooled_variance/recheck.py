"""Recheck E05 files without modifying any render, ledger, selection or session."""

import csv
from collections import Counter

from .data import REPORT, ROOT, canonical, check, read_json, sha256, sources


def recheck():
    """Reconcile existing dataset and plan hashes with the earlier verification record."""
    assert __debug__
    verified = read_json(REPORT / "dataset-audit.json")
    plan = read_json(REPORT / "split-seeds.json")
    assert sources() == plan["code"]
    assert sha256(REPORT / "split-seeds.json") == verified["plan_sha256"]
    assert sha256(ROOT.parent / "dataset.json") == plan["v1_sha256"]
    assert sha256(ROOT / "dataset.json") == verified["dataset_sha256"]
    assert sha256(REPORT / "checksums.csv") == verified["checksums_sha256"]
    assert sha256(REPORT / "sessions.csv") == verified["sessions_sha256"]
    assert sha256(REPORT / "reserved-manifest.json") == verified["test_manifest_sha256"]
    db = read_json(ROOT / "dataset.json")
    assert db["plan_sha256"] == canonical(plan)
    rows = {r["id"]: r for r in db["layouts"]}
    assert {r["id"] for r in plan["parents"]} == set(rows) and len(rows) == len(db["layouts"]) == 90
    assert (
        Counter(v["split"] for v in rows.values())
        == plan["config"]["expected"]
        == verified["by_split"]
    )
    assert read_json(REPORT / "reserved-manifest.json") == {
        p: v for p, v in rows.items() if v["split"] == "test-v2"
    }
    with (REPORT / "checksums.csv").open(newline="", encoding="utf-8") as stream:
        checksums = {v["path"]: v["sha256"] for v in csv.DictReader(stream)}
    assert len(checksums) == verified["layout_files"] == 810
    with (REPORT / "sessions.csv").open(newline="", encoding="utf-8") as stream:
        sessions = {v["runtime_id"]: v for v in csv.DictReader(stream) if v["runtime_id"]}
    exports = {}
    for runtime, s in sessions.items():
        log = read_json(REPORT / "sessions" / (s["session"] + ".json"))
        assert log["endpoint"] == runtime and len(log["exports"]) == int(s["verified_layouts"])
        for item in log["exports"]:
            key = item["id"]
            assert key not in exports and item["verified"] < (
                s["verified_absent"] or s["active_confirmed"]
            )
            exports[key] = (runtime, item["remote"]["manifest"])
    assert set(exports) == set(rows)
    seeds = set()
    total = 0
    for rec in plan["parents"]:
        row = rows[rec["id"]]
        assert exports[rec["id"]] == (row["runtime_id"], row["manifest_sha256"])
        location = ROOT / rec["split"] / rec["id"]
        assert row == check(location, rec, plan["code"])
        # Consume each checksum exactly once. An extra ledger entry survives the loop and fails the
        # final coverage check.
        assert checksums.pop((ROOT / row["manifest"]).as_posix()) == row["manifest_sha256"]
        total += row["bytes"]
        for filename, info in read_json(location / "manifest.json")["files"].items():
            assert checksums.pop((location / filename).as_posix()) == info["sha256"]
            assert not seeds.intersection(info["seeds"])
            seeds.update(info["seeds"])
    assert (
        not checksums
        and len(seeds) == verified["seeds_consumed"]
        and total == verified["verified_bytes"]
    )
    print(
        "Verified",
        len(rows),
        "layouts,",
        total,
        "bytes,",
        len(seeds),
        "unique seeds,",
        len(exports),
        "export receipts",
    )


if __name__ == "__main__":
    recheck()
