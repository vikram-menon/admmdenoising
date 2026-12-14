"""Reopen, re-hash and reconcile all downloaded exports. No method access."""

import argparse
from collections import Counter
from pathlib import Path

from .data import (
    CONFIG,
    REPORT,
    ROOT,
    canonical,
    flagged,
    immutable,
    index,
    read_json,
    sha256,
    write_json,
)
from .metrics import save_csv
from .pilot import release_check


def audit(final):
    """Reconcile released render sessions, downloaded layouts and their verified file inventory."""
    logs = release_check()
    plan = read_json(REPORT / "split-seeds.json")
    assert plan["config_sha256"] == sha256(CONFIG)
    assert plan["v1_sha256"] == sha256(ROOT.parent / "dataset.json")
    db = index(plan)
    exports = {}
    records = []
    for log in sorted(logs, key=lambda r: r["started"]):
        assigned = bool(log.get("endpoint"))
        records.append(
            dict(
                session=log["name"],
                runtime_id=log.get("endpoint"),
                requested=log["requested"],
                device=log.get("hardware", {}).get("gpu"),
                variant=log.get("hardware", {}).get("variant"),
                start=log["started"],
                allocated=log.get("allocated"),
                verified_absent=log.get("checked"),
                status=(
                    "absent without stop"
                    if log.get("retained_requested") and log["released"]
                    else "released"
                    if log["released"]
                    else "retained"
                )
                if assigned
                else "unallocated",
                active_confirmed=log.get("active_checked"),
                verified_layouts=len(log["exports"]),
            )
        )
        for e in log["exports"]:
            p = e["id"]
            assert (
                p not in exports
                and assigned
                and e["verified"] < (log["checked"] if log["released"] else log["active_checked"])
            )
            assert (
                db[p]["runtime_id"] == log["endpoint"]
                and db[p]["manifest_sha256"] == e["remote"]["manifest"]
            )
            exports[p] = e
    assert set(db) == set(exports)
    save_csv(REPORT / "sessions.csv", records)
    remaining = [r["id"] for r in plan["parents"] if r["id"] not in db]
    total = sum(v["bytes"] for v in db.values())
    summary = dict(
        layouts=len(db),
        inputs=6 * len(db),
        references=2 * len(db),
        layout_files=9 * len(db),
        verified_bytes=total,
        by_split=dict(Counter(r["split"] for r in db.values())),
        allocated=sum(bool(l.get("endpoint")) for l in logs),
        released=sum(bool(l.get("endpoint")) and l["released"] for l in logs),
        retained=[l["endpoint"] for l in logs if not l["released"]],
        absent_without_stop=[
            l["endpoint"] for l in logs if l.get("retained_requested") and l["released"]
        ],
        missing=remaining,
        unresolved=[r["id"] for r in db.values() if r["unresolved"]],
        dataset_sha256=sha256(ROOT / "dataset.json"),
        plan_sha256=sha256(REPORT / "split-seeds.json"),
        test_plan=read_json(REPORT / "reserved-plan.json"),
        sessions_sha256=sha256(REPORT / "sessions.csv"),
    )
    files, quality, inventory = [], [], []
    used = set()
    for p, r in db.items():
        manifest = ROOT / r["manifest"]
        data = read_json(manifest)
        for f, item in data["files"].items():
            assert item["sha256"] == r["files"][f] and not used.intersection(item["seeds"])
            used.update(item["seeds"])
            files.append(
                dict(
                    split=r["split"],
                    parent=p,
                    path=(manifest.parent / f).as_posix(),
                    bytes=item["bytes"],
                    sha256=item["sha256"],
                    spp=item["spp"],
                    first_seed=item["seeds"][0],
                    last_seed=item["seeds"][-1],
                )
            )
        files.append(
            dict(
                split=r["split"],
                parent=p,
                path=manifest.as_posix(),
                bytes=manifest.stat().st_size,
                sha256=r["manifest_sha256"],
                spp=None,
                first_seed=None,
                last_seed=None,
            )
        )
        for iteration in data["qa"]:
            for region, stats in iteration["regions"].items():
                quality.append(
                    dict(
                        split=r["split"],
                        family=r["family"],
                        parent=p,
                        spp=iteration["spp"],
                        region=region,
                        **stats,
                        final=iteration["spp"] == r["reference_spp"],
                        unresolved=r["unresolved"],
                    )
                )
        inventory.append({k: v for k, v in r.items() if k != "files"})
    assert len({r["sha256"] for r in files}) == len(files)
    assert sum(v["bytes"] for v in files) == total
    if files:
        save_csv(REPORT / "checksums.csv", files)
        save_csv(REPORT / "reference-qa.csv", quality)
        save_csv(REPORT / "inventory.csv", inventory)
    if final:
        assert not remaining and plan["config"]["expected"] == summary["by_split"]
        # Record the held-out identities separately so later studies can verify membership without
        # reading the test images.
        sealed = {k: v for k, v in db.items() if v["split"] == "test-v2"}
        assert len(sealed) == 20
        summary["test_manifest_sha256"] = immutable(REPORT / "reserved-manifest.json", sealed)
        summary["seeds_consumed"] = len(used)
        summary["checksums_sha256"] = sha256(REPORT / "checksums.csv")
    write_json(REPORT / ("dataset-audit.json" if final else "snapshot.json"), summary)
    print({k: v if k != "missing" else len(v) for k, v in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    audit(parser.parse_args().final)
