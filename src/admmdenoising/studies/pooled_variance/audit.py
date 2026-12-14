"""Independent checks for the E05 archived fixed subset and parent ledger."""

import csv
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case

from .data import (
    ART,
    INPUTS,
    REPORT,
    ROOT,
    canonical,
    read_inputs,
    read_json,
    sha256,
    write_json,
)
from .design import transfer
from .maps import Maps
from .metrics import save_csv
from .pilot import release_check


def footprint(plan, coarse):
    # Translation, rotation and mirror invariant. Keep all dimensions for
    # the principal comparison. Coarse occupancy is a cautionary diagnostic.
    """Canonicalize floor plans under translation, rotation and reflection."""
    codes = {"g": "r42", "o": "r38", "b": "r55"}
    coords = [
        (x, y, "occupied" if coarse else codes.get(tag, tag))
        for y, row in enumerate(plan.split("/"))
        for x, tag in enumerate(row)
        if tag != "."
    ]
    versions = []
    for sx, sy, swap in itertools.product((-1, 1), repeat=3):
        raw = [(sx * x, sy * y, k) if swap > 0 else (sx * y, sy * x, k) for x, y, k in coords]
        a = min(c[0] for c in raw)
        b = min(c[1] for c in raw)
        versions.append(tuple(sorted((x - a, y - b, k) for x, y, k in raw)))
    return canonical(min(versions))


def parents(plan):
    """Check scene uniqueness and flag repeated coarse occupancy patterns."""
    seen = defaultdict(list)
    complete = {}
    for p in plan["parents"]:
        if p["mesh"]:
            continue
        full = footprint(p["floor_plan"], False)
        assert full not in complete
        complete[full] = p["id"]
        seen[footprint(p["floor_plan"], True)].append((p["id"], p["split"]))
    assert len(complete) == 86
    collisions = [v for v in seen.values() if len(v) > 1]
    return dict(
        typed_unique=len(complete),
        occupancy_unique=len(seen),
        occupancy_matches=collisions,
        templates=dict(Counter(p["template"] for p in plan["parents"])),
        v1_exact_matches=sorted(
            set(plan["v1_geometry"].values()) & {p["geometry"] for p in plan["parents"]}
        ),
        typed_fingerprints=complete,
    )


def read(path):
    """Stream the archived audit ledger by column name."""
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def review(phase):
    """Reconcile the fixed method subset, receipts and paired results for this phase."""
    release_check()
    plan = read_json(REPORT / "split-seeds.json")
    write_json(REPORT / "parent-checks.json", parents(plan))
    subset = REPORT / phase
    coverage = read_json(subset / "coverage.json")
    for record in ("coverage.json", "figures.json"):
        for filename, h in read_json(subset / record)["hashes"].items():
            assert sha256(subset / filename) == h
    for record in ("smoke-environment.json",):
        for path, h in read_json(REPORT / record)["source"].items():
            source = Path(path)
            if phase == "fixed-3" and source.name == "followup_e05.py":
                source = REPORT / "pilot-3" / "followup_e05.py.txt"
            assert sha256(source) == h, path
    registry = transfer()
    assert registry == read_json(subset / "method-registry.json")
    labels = registry["aliases"]
    receipt = read_json(REPORT / (phase + "-receipts.json"))
    schedule = read_json(REPORT / (phase + "-plan.json"))
    assert receipt["plan_sha256"] == sha256(REPORT / (phase + "-plan.json"))
    assert len(receipt["records"]) == len(schedule["entries"])
    db = {v["id"]: v for v in read_json(ROOT / "dataset.json")["layouts"]}
    recs = {p["id"]: p for p in plan["parents"] if p["split"] == "dev-v2"}
    matches = 0
    map_checks = 0
    for e in schedule["entries"]:
        key = e["case"]
        folder = ART / phase / key
        assert sha256(folder / "receipt.json") == receipt["records"][key]
        saved = read_case(folder)
        assert saved["metadata"]["entry"] == e and e["split"] == "dev-v2"
        d, _ = read_inputs(recs[e["parent"]], e["spp"], e["repeat"], db[e["parent"]])
        maps = Maps(d)
        rows = {r["method"]: r for r in saved["results"]}
        for k, rho in ((2, 0.5), (8, 0.75)):

            def row(name):
                """Find a fixed-budget comparison through its method alias."""
                return rows[labels[f"pool/fixed/k{k}/" + name]]

            w = maps.weight("pooled", rho, 0.9)
            # All variants use the same FFDNet noise field. Recompute that digest once, then check
            # each solver penalty separately.
            hashed = digest(maps.conditioning("spatial", 15)[0])
            for variant in (
                "scalar",
                "pooled",
                "firefly",
                "flat",
                "histogram",
                *[f"s{i}" for i in range(12026, 12031)],
            ):
                r = row(variant)
                assert r["c_sha256"] == hashed and r["w_sha256"] == digest(
                    maps.weight(r["solver"], rho, r["alpha"], r["permutation"])
                )
                assert abs(r["w_mean"] - rho) < 1e-6
                map_checks += 1
        if (ART / "smoke-local" / key / "receipt.json").exists():
            old = read_case(ART / "smoke-local" / key)
            for r in old["results"]:
                actual = rows[r["method"]]
                assert actual["prediction_sha256"] == r["prediction_sha256"]
                assert actual["scores"] == r["scores"]
                matches += 1
    assert matches == 180
    records = {}
    for row in read(subset / "per-case.csv"):
        key = row["case"], row["reference"], row["method"]
        assert key not in records and row["status"] == "ok"
        assert float(row["q"]) == float(row["rgb_rmse"]) / float(row["raw_rgb_rmse"])
        records[key] = float(row["q"])
    assert len(records) == coverage["direct_rescores"]
    seen = set()
    for r in read(subset / "paired.csv"):
        c, t, label = r["case"], r["reference"], r["contrast"]
        assert (c, t, label) not in seen
        seen.add((c, t, label))
        a, b = registry["pairs"][label]
        baseline = (
            np.mean([records[c, t, j] for j in b]) if isinstance(b, list) else records[c, t, b]
        )
        assert abs(records[c, t, a] - baseline - float(r["delta_q"])) < 1e-12
    assert len(seen) == len(schedule["entries"]) * 3 * len(registry["pairs"])
    stats = dict(
        source_sha256=sha256(Path(__file__)),
        records=len(records),
        paired_rows=len(seen),
        independently_rebuilt_weights=map_checks,
        repeated_predictions_and_scores=matches,
        coverage_sha256=sha256(subset / "coverage.json"),
        figures_sha256=sha256(subset / "figures.json"),
        parent_sha256=sha256(REPORT / "parent-checks.json"),
        verified_utc_source="local receipts",
        local_predictions_bytes=sum(
            (ART / phase / r["case"] / "arrays.npz").stat().st_size for r in schedule["entries"]
        ),
    )
    write_json(subset / "verification.json", stats)
    print(stats)


if __name__ == "__main__":
    review(sys.argv[1])
