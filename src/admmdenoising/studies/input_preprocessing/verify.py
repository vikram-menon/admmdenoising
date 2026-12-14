"""Independent E04 closeout audit of linear arrays, contrasts, plots and roadmap."""

import argparse
import csv
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    read_references,
    require_hash,
)
from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case

from .run import paths, verify_history


def table(report, name):
    """Read a named report table as rows keyed by column name."""
    with (report / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def links(documents, destination):
    """Resolve local documentation links relative to their source files."""
    count = 0
    for path in documents:
        for target in re.findall(r"\]\(([^()\n]+)\)", path.read_text(encoding="utf-8")):
            if "://" in target:
                continue
            file, _, anchor = target.partition("#")
            dest = path.parent / file if file else path
            assert dest.exists() or dest.resolve() == destination.resolve(), (path, target)
            if anchor:
                body = dest.read_text(encoding="utf-8")
                headings = re.findall(r"^#+ (.*)$", body, re.MULTILINE)
                slugs = [re.sub("[^a-z0-9 -]", "", x.lower()).replace(" ", "-") for x in headings]
                assert f'id="{anchor}"' in body or anchor in slugs, (path, target)
            count += 1
    return count


def audit_arrays(plan, report, artifact, analysis):
    """Check the selected schedule and independently score archived arrays."""
    selection, lock, schedule = (
        read_json(report / f"{p}.json") for p in ("selection", "lock", "legacy-plan")
    )
    assert (
        lock["selection_sha256"] == analysis["selection_sha256"]
        and schedule["lock"] == analysis["lock_sha256"]
    )
    assert (
        plan["created_utc"]
        < selection["created_utc"]
        <= lock["created_utc"]
        < schedule["created_utc"]
    )
    scores, rescore = {}, []
    fields = ("q", "rgb_rmse", "dim_rmse", "highlight_rmse", "dim_gradient_rmse", "total_s")
    for row in table(report, "per-case"):
        k = row["case"], row["method"], row["reference"]
        assert k not in scores and row["status"] == "ok" and row["zero_raw_error"] == "False"
        for f in fields:
            row[f] = float(row[f])
        scores[k] = row
    inventory = list(case_inventory(Path(plan["config"]["legacy_root"])))
    assert [c for _, c in inventory] == plan["cases"]
    first = last = ""
    evidence = Counter()
    for case, c in inventory:
        key, folder = case.key, artifact / case.key
        entry = analysis["receipts"][key]
        check = folder / "receipt.json"
        require_hash(check, entry["receipt"])
        clock = read_json(check)["finished"]
        if c["split"] == "development":
            assert lock["dev_receipts"][key] == entry["receipt"] and clock < lock["created_utc"]
            last = max(last, clock)
        else:
            assert schedule["created_utc"] < clock
            first = min(first or clock, clock)
        saved = read_case(folder)
        assert saved["metadata"]["run_sha256"] == analysis["run_sha256"]
        assert saved["metadata"]["input_sha256"] == c["input_sha256"]
        assert saved["arrays_sha256"] == entry["bundle"]
        require_hash(Path(entry["e03"]["path"]), entry["e03"]["sha256"])
        refs = read_references(case)
        methods = plan["methods"][str(case.spp)]
        raw = case.observation()["beauty"].astype(np.float64)
        with np.load(folder / "arrays.npz", allow_pickle=False) as z:
            assert set(z.files) == {m["method"] for m in methods} | {"C", "firefly", "pooled"}
            assert np.array_equal(z["raw"], raw)
            errors = {r: np.mean((raw - x) ** 2) ** 0.5 for r, x in refs.items()}
            hashes = {r: digest(x) for r, x in refs.items()}
            for spec in methods:
                name = spec["method"]
                image = z[name]
                fingerprint = digest(image)
                evidence[c["split"]] += 1
                for ref, target in refs.items():
                    row = scores[key, name, ref]
                    assert (
                        row["prediction_sha256"] == entry["bundle"]
                        and row["prediction_hash"] == fingerprint
                    )
                    assert (
                        row["input_sha256"] == c["input_sha256"]
                        and row["reference_sha256"] == hashes[ref]
                    )
                    assert int(row["calls"]) == spec["step"] and row["model"] == spec["model"]
                    err = float(np.sqrt(np.mean((image - target) ** 2)))
                    assert abs(float(row["raw_rgb_rmse"]) - errors[ref]) < 1e-15
                    assert abs(row["q"] - err / errors[ref]) < 1e-13
                    rescore.append(abs(row["rgb_rmse"] - err))
        assert all(v > 0 for v in errors.values())
    assert len(scores) == len(rescore) == plan["planned_scoring_rows"] and max(rescore) < 1e-15
    assert dict(evidence) == plan["planned_prediction_cells"]
    return scores, dict(
        cells=dict(evidence),
        fresh_rgb_rmse=len(rescore),
        max_error=max(rescore),
        last_development=last,
        first_legacy=first,
        lock=lock["created_utc"],
    )


def audit_pairs(report, scores):
    """Recreate per-case comparisons and verify reported aggregate differences."""
    unique = set()
    groups = defaultdict(list)
    shared = ("q", "rgb_rmse", "dim_rmse", "highlight_rmse", "dim_gradient_rmse")
    for row in table(report, "paired"):
        case, ref, cand, base = (row[k] for k in ("case", "reference", "candidate", "baseline"))
        k = case, ref, cand, base
        assert k not in unique
        unique.add(k)
        a, b = scores[case, cand, ref], scores[case, base, ref]
        assert (
            a["input_sha256"] == b["input_sha256"]
            and a["reference_sha256"] == b["reference_sha256"]
        )
        for m in shared:
            assert float(row["candidate_" + m]) == a[m] and float(row["baseline_" + m]) == b[m]
            assert float(row["delta_" + m]) == a[m] - b[m]
        assert float(row["delta_total_s"]) == a["total_s"] - b["total_s"]
        groups[a["split"], ref, cand, base].append((a, b))
    assert len(groups) == 458 * 6
    assert len(unique) == 446 * 90 + 12 * 45 == 40680
    aggregates = 0
    signs = defaultdict(dict)
    for r in table(report, "gains"):
        split, ref, cand, base, scope, parent, n = (
            r[k] for k in ("split", "reference", "candidate", "baseline", "scope", "parent", "spp")
        )
        block = [
            (a, b)
            for a, b in groups[split, ref, cand, base]
            if (parent == "all" or a["parent_scene"] == parent) and (n == "0" or a["spp"] == n)
        ]
        assert int(r["n"]) == len(block) > 0
        # All strata are balanced, so an independent flat mean agrees here.
        for field in shared:
            x = fmean(a[field] for a, b in block)
            y = fmean(b[field] for a, b in block)
            assert abs(float(r["delta_" + field]) - (x - y)) < 1e-13
            assert abs(float(r["gain_pct_" + field]) - 100 * (1 - x / y)) < 1e-9
        ds = [a["q"] - b["q"] for a, b in block]
        assert int(r["wins"]) == sum(v < -1e-7 for v in ds)
        assert int(r["losses"]) == sum(v > 1e-7 for v in ds)
        assert int(r["ties"]) == sum(abs(v) <= 1e-7 for v in ds)
        assert ref not in signs[split, cand, base, scope, parent, n]
        signs[split, cand, base, scope, parent, n][ref] = [float(r["delta_" + k]) for k in shared]
        aggregates += 1
    for s in table(report, "reference-sensitivity"):
        v = signs.pop(
            tuple(s[k] for k in ("split", "candidate", "baseline", "scope", "parent", "spp"))
        )
        assert len(v) == 3
        for j, field in enumerate(shared):
            values = [u[j] for u in v.values()]
            tol = 1e-7 if j == 0 else 1e-12
            assert s["sign_flip_" + field] == str(min(values) < -tol and max(values) > tol)
    assert not signs and aggregates == 28350
    return dict(pairs=len(unique), aggregate_effects=aggregates, contrasts=len(groups) // 6)


def audit_documents(report, plan, checks):
    """Check the report and roadmap against the analysis evidence."""
    roadmap = Path("report/EXPERIMENT_ROADMAP.md")
    docs = [roadmap, report.parent / "HANDOFF.md", report / "FINDINGS.md", report / "REPRODUCE.md"]
    home, hand, findings, _ = (file.read_text(encoding="utf-8") for file in docs)
    section = home.split('id="e04-results"')[1].split("### Original E04")[0]
    assert "**Next experiment — [E05](#e05)" in home and "Work only on E05." in home
    assert "| [E04](#e04) | [Complete](followups/E04/HANDOFF.md)" in home
    assert home.count("**E04 amendment · 2026-12-11") == 4
    assert "E09 and E10 reviewed with no protocol changes" in home
    for number in [*checks["cells"].values(), checks["pairs"], checks["fresh_rgb_rmse"]]:
        assert f"{number:,}" in section and f"{number:,}" in hand
    winners = {
        r["method"]: r
        for r in table(report, "winners")
        if r["split"] == "legacy" and r["reference"] == "A" and r["scope"] == "all"
    }
    assert len(winners) == 47
    for name in (
        "oidn-direct",
        "spatial-direct",
        "oidn-median-3x3-8",
        "spatial-median-5x5-8",
        "oidn-short-firefly",
        "spatial-short-pooled-relative",
        "oidn-weaker-firefly",
    ):
        r = winners[name]
        assert f"{float(r['q']):.5f}" in section
    for name in ("oidn-direct", "spatial-direct", "spatial-short-pooled-relative"):
        row = winners[name]
        assert f"{1000 * float(row['total_s']):.2f} ms" in section
    for name in ("spatial-short-pooled-relative", "oidn-short-firefly"):
        assert f"{float(winners[name]['rgb_rmse']):.6f}" in section
    assert (
        f"{float(winners['spatial-short-pooled-relative']['pooling_s']) * 1000:.2f} ms" in section
    )
    for name in ("median-3x3-8", "median-5x5-8"):
        block = [
            r
            for r in table(report, "preprocessing-support")
            if r["split"] == "legacy" and r["preprocessing"] == name
        ]
        changed, total = [sum(int(r[f]) for r in block) for f in ("changed", "pixels")]
        assert f"{changed} of {total:,}" in section and f"{changed} / {total:,}" in findings
        assert all(int(r["changed"]) == 0 for r in block if r["family"] == "rooms")
    gain_targets = [
        ("spatial-short-pooled-relative", "spatial-median-5x5-8", "gain_pct_q"),
        ("spatial-short-pooled-relative", "oidn-direct", "gain_pct_q"),
        ("spatial-short-scalar", "spatial-direct", "gain_pct_q"),
        ("spatial-short-pooled-relative", "spatial-short-scalar", "gain_pct_q"),
        ("spatial-short-firefly", "spatial-short-scalar", "gain_pct_q"),
        ("oidn-gmon-5", "oidn-direct", "gain_pct_q"),
        ("spatial-gmon-5", "spatial-direct", "gain_pct_q"),
    ]
    checked = 0
    for r in table(report, "gains"):
        if r["split"] != "legacy" or r["reference"] != "A":
            continue
        a, b = r["candidate"], r["baseline"]
        if r["scope"] == "all" and (a, b, "gain_pct_q") in gain_targets:
            field = "gain_pct_q"
        elif (
            r["parent"] == "rooms-held"
            and r["scope"] == "parent-spp"
            and a.endswith("-pooled-relative")
            and (b == a.replace("pooled-relative", "scalar"))
        ):
            field = "gain_pct_dim_rmse"
        else:
            continue
        assert f"{abs(float(r[field])):.2f}%" in section, (a, b, field)
        checked += 1
    assert checked == 11
    for name in (
        "oidn-direct",
        "spatial-direct",
        "oidn-median-3x3-8",
        "spatial-median-5x5-8",
        "oidn-short-firefly",
        "oidn-eight-scalar",
        "spatial-short-scalar",
        "spatial-short-firefly",
        "spatial-short-pooled-relative",
        "spatial-eight-pooled-relative",
    ):
        r = winners[name]
        text = " | ".join(
            [
                f"{float(r['q']):.5f}",
                *[
                    f"{1000 * float(r[x]):.4f}"
                    for x in ("rgb_rmse", "rooms_dim_rmse", "highlight_rmse")
                ],
                f"{1000 * float(r['total_s']):.1f}",
            ]
        )
        assert text in hand.replace("**", "") and text in findings.replace("**", ""), (name, text)
    return dict(
        local_links=links(docs, report / "verification.json"),
        roadmap_effects=checked,
        documents={p.as_posix(): sha256(p) for p in docs},
    )


def main(run):
    """Verify the run, tables, plots and document links before recording their digests."""
    artifact, report = paths(run)
    plan, analysis, figures = (
        read_json(report / (name + ".json")) for name in ("run", "analysis", "figures")
    )
    # A previous case failure needs resolution even if all expected summary files exist.
    assert run == plan["run_id"] and not list((artifact / "errors").rglob("*.json"))
    checks = dict(run=run, revision=plan["revision"])
    for name in ("run", "lock", "selection"):
        checks[name + "_sha256"] = require_hash(
            report / (name + ".json"), analysis[name + "_sha256"]
        )
    verify_history(plan["config"])
    require_hash(Path(plan["config_path"]), plan["config_sha256"])
    for path, value in plan["source_sha256"].items():
        require_hash(Path(path), value)
    for asset in plan["assets"].values():
        require_hash(Path(asset["path"]), asset["sha256"])
    for p, h in plan["assets"]["oidn"]["dlls"].items():
        require_hash(Path(p), h)
    for asset in plan["directml"]["exports"].values():
        require_hash(Path(asset["path"]), asset["sha256"])
    for name, h in analysis["source"].items():
        require_hash(source_file(name), h)
    require_hash(source_file("e04_figures.py"), figures["source"])
    for name, h in {**analysis["score_hashes"], **figures["diagnostics"]}.items():
        require_hash(report / name, h)
    for fig in figures["figures"].values():
        require_hash(report / fig["path"], fig["sha256"])
        with Image.open(report / fig["path"]) as img:
            img.verify()
    assert len(figures["figures"]) == 4
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and not result.skipped
    checks.update(
        tests=result.testsRun,
        figures=len(figures["figures"]),
        missing=0,
        failed=0,
        calls=sum(1 for _ in table(report, "traces")),
    )
    assert checks["calls"] == plan["planned_calls"] == 6090
    scores, details = audit_arrays(plan, report, artifact, analysis)
    checks.update(details)
    checks.update(audit_pairs(report, scores))
    checks.update(audit_documents(report, plan, checks))
    checks.update(
        verified_files={
            p.as_posix(): sha256(p)
            for p in sorted(report.rglob("*"))
            if p.is_file() and p.name != "verification.json"
        },
        sources={
            p.as_posix(): sha256(p)
            for p in [
                *Path(__file__).parent.glob("*.py"),
                *Path("tests/studies/input_preprocessing").glob("test_*.py"),
            ]
        },
    )
    write_json(report / "verification.json", checks)
    print({k: v for k, v in checks.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    if not __debug__:
        parser.error("Assertions are required")
    main(parser.parse_args().run_id)
