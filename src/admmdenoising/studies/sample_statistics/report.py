"""Assemble E03 delivery tables from hash-verified predictions and score receipts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file
from admmdenoising.studies.pilot_checkpoints.run import require_hash

from .analysis import CsvSink, analysis, take
from .design import design
from .run import lock_check, paths, read_case
from .score import fingerprint, read_table, write_table


def output_groups(rep):
    """Resolve independent destinations for estimator, oracle and shared outputs."""
    return dict(estimators=rep / "estimators", oracle=rep / "oracle", core=rep)


def source_hashes():
    """Fingerprint the source files behind the analysis."""
    return {
        **fingerprint(),
        **{k: sha256(source_file(k)) for k in ("e03_report.py", "e03_analysis.py")},
    }


def assemble(art, rep, plan, choices, preview):
    """Join verified case scores into the reporting groups for the permitted stage."""
    roots = output_groups(rep)
    for path in roots.values():
        path.mkdir(parents=True, exist_ok=True)
    writers, totals = {}, defaultdict(Counter)
    score_receipts, audit, seen_refs = {}, [], defaultdict(set)
    wanted, got, physical = Counter(), Counter(), Counter()
    for e in plan["cases"]:
        if preview and e["split"] != "development":
            continue
        case = e["case"]
        folder = art / "scores-v2" / case
        saved = read_json(folder / "receipt.json")
        assert saved["metadata"]["run"] == sha256(rep / "run.json")
        assert saved["metadata"]["sources"] == fingerprint()
        score_receipts[case] = sha256(folder / "receipt.json")
        split = e["split"]
        for sec, sid, control, c, w, k, ref in design(plan, split, choices):
            for target in ("B" if ref == "A" else "A",) if ref else ("A", "B", "mean-AB"):
                wanted[sec, case, sid, control, target] += 1
        estimator_tids, low_tids = set(), set()
        for sec, h in saved["metadata"]["receipts"].items():
            src = art / sec / case
            require_hash(src / "receipt.json", h)
            record = read_case(src)
            assert record["metadata"]["run_sha256"] == saved["metadata"]["run"]
            if sec == "estimators":
                estimator_tids = {
                    r["tid"] for r in record["rows"] if "tid" in r and r["section"] == "estimators"
                }
                low_tids = {
                    r["tid"] for r in record["rows"] if "tid" in r and r["section"] != "estimators"
                }
            calls = sum(len(t) - 1 for t in record["traces"].values()) + len(
                record.get("conditioning", {})
            )
            assert calls == saved["checks"][sec]["main_calls"]
            totals[sec].update(saved["checks"][sec])
            audit.append(
                dict(
                    case=case,
                    split=split,
                    store=sec,
                    **saved["checks"][sec],
                    arrays_sha256=record["arrays_sha256"],
                    receipt_sha256=h,
                    score_receipt_sha256=score_receipts[case],
                )
            )
        for rel, expected_hash in saved["hashes"].items():
            require_hash(folder / rel, expected_hash)
            sub, filename = rel.split("/")
            for row in read_table(folder / rel):
                group = sub
                if filename in ("per-case.csv", "timing.csv"):
                    section = row["section"]
                    group = section if section in ("estimators", "oracle") else "core"
                    if filename == "per-case.csv":
                        assert (
                            row["case"] == case
                            and row["split"] == split
                            and row["input_sha256"] == e["input_sha256"]
                        )
                        got[section, case, row["setting"], row["control"], row["reference"]] += 1
                        seen_refs[case, row["prediction_id"]].add(row["reference"])
                    else:
                        physical[group, case, row["prediction_id"]] += 1
                if filename in ("packing.csv", "raw.csv"):
                    group = "core"
                locations = [group]
                if filename == "traces.csv" and sub == "estimators":
                    locations = []
                    if row["trajectory"] in estimator_tids:
                        locations.append("estimators")
                    if row["trajectory"] in low_tids:
                        locations.append("core")
                    assert locations
                for loc in locations:
                    path = roots[loc] / filename
                    if path not in writers:
                        writers[path] = CsvSink(path)
                    writers[path].add(row)
    counts = {p.relative_to(rep).as_posix(): writer.finish() for p, writer in writers.items()}
    assert got == wanted and set(got.values()) == {1}
    coverage = defaultdict(list)
    for (sec, case, sid, control, ref), n in sorted(wanted.items()):
        dest = sec if sec in ("estimators", "oracle") else "core"
        coverage[dest].append(
            dict(
                section=sec,
                case=case,
                setting=sid,
                control=control,
                reference=ref,
                expected=n,
                completed=got[sec, case, sid, control, ref],
                missing=0,
                failed=0,
            )
        )
    for group, rows in coverage.items():
        write_table(roots[group] / "coverage.csv", rows)
    write_table(rep / "execution.csv", audit)
    assert counts["estimators/per-case.csv"] == (21384 if preview else 35640)
    assert counts["estimators/regions.csv"] == counts["estimators/per-case.csv"]
    assert counts["estimators/timing.csv"] == (7128 if preview else 11880)
    assert counts["estimators/split-checks.csv"] == (216 if preview else 360)
    assert counts["raw.csv"] == (54 if preview else 90)
    if not preview:
        assert counts["oracle/per-case.csv"] == 6264
    assert all(v["zero_denoms"] == 0 for v in totals.values())
    by_stage = Counter((sec, case.split("/")[0].split("-")[-1]) for sec, case, *_ in wanted)
    return dict(
        counts=counts,
        totals={k: dict(v) for k, v in totals.items()},
        scores_by_section_and_split={f"{sec}-{split}": n for (sec, split), n in by_stage.items()},
        unique_images_by_group={
            k: sum(group == k for group, case, pid in physical) for k in coverage
        },
        score_receipts=score_receipts,
    )


def compare_oracles(rep):
    """Same heldout case, reference, full-image inputs, center and solver budget."""
    oracle = {}
    for row in read_table(rep / "oracle/per-case.csv"):
        if row["control"] in ("raw-error", "advantage", "rank-raw-error", "rank-advantage"):
            sig = tuple(
                row[k]
                for k in (
                    "case",
                    "setting",
                    "reference",
                    "k",
                    "rho",
                    "sigma_255",
                    "conditioning",
                    "direct_id",
                )
            )
            oracle[sig, row["control"]] = row
    out = CsvSink(rep / "oracle/estimator-gaps.csv")
    for row in read_table(rep / "estimators/per-case.csv"):
        if row["split"] != "legacy" or row["step"] != row["k"]:
            continue
        sig = tuple(
            row[k]
            for k in (
                "case",
                "setting",
                "reference",
                "k",
                "rho",
                "sigma_255",
                "conditioning",
                "direct_id",
            )
        )
        # The diagnostic constructs weights from one independent reference and scores them against
        # the other. Their mean cannot serve as an independent target.
        if row["reference"] == "mean-AB":
            continue
        for name in ("raw-error", "advantage", "rank-raw-error", "rank-advantage"):
            o = oracle[sig, name]
            assert (
                o["raw_rgb_rmse"] == row["raw_rgb_rmse"] and o["map_reference"] != row["reference"]
            )
            out.add(
                {
                    **take(
                        row,
                        "case",
                        "setting",
                        "control",
                        "reference",
                        "k",
                        "rho",
                        "conditioning",
                        "calls",
                    ),
                    "oracle": name,
                    "uses_reference": True,
                    "built_from": o["map_reference"],
                    "oracle_q": o["q"],
                    "estimator_q": row["q"],
                    **{
                        "oracle_minus_" + k: float(o[k]) - float(row[k])
                        for k in (
                            "q",
                            "rgb_rmse",
                            "dim_rmse",
                            "dim_low_variance_rmse",
                            "highlight_rmse",
                        )
                    },
                }
            )
    assert out.finish() == 12 * 9 * 41 * 2 * 4


def report(run, preview):
    """Rebuild the report and its evidence index for preview or final use."""
    art, rep = paths(run)
    h = sha256(rep / "run.json")
    eh = sha256(rep / "estimators/manifest.json")
    plan = read_json(rep / "run.json")
    for path, digest in plan["source_sha256"].items():
        require_hash(Path(path), digest)
    chosen = lock_check(rep, h, eh)
    lock = read_json(rep / "lock.json")
    for case, digest in lock["dev_receipts"].items():
        require_hash(art / "estimators" / case / "receipt.json", digest)
    configs = read_json(rep / "selection.json")
    configs["estimators"] = read_json(rep / "estimators/selection.json")["settings"]
    if not preview:
        runtime = read_json(rep / "legacy-plan.json")
        assert (
            runtime["selection_lock"] == sha256(rep / "lock.json")
            and lock["created_utc"] <= runtime["created_utc"]
        )
    results = assemble(art, rep, plan, chosen, preview)
    print("Verified", results["counts"], flush=True)
    results.update(
        run_sha256=h,
        estimator_manifest_sha256=eh,
        lock_sha256=sha256(rep / "lock.json"),
        source_hashes=source_hashes(),
        preview=preview,
        failed=0,
        missing=0,
    )
    roots = output_groups(rep)
    results["reports"] = {}
    for group, path in roots.items():
        if group == "oracle" and preview:
            continue
        results["reports"][group] = analysis(path, configs)
        print("Paired", group, results["reports"][group], flush=True)
    write_table(
        rep / "conditioning.csv",
        [r for r in read_table(rep / "summary.csv") if r["section"] == "conditioning"],
    )
    if not preview:
        compare_oracles(rep)
    # Hash this stage's products only. The next module regenerates the secondary
    # diagnostics, including when a development preview is replaced by the full run.
    secondary = {"split-cost.csv", "concentration.csv", "center-sensitivity.csv"}
    results["table_sha256"] = {
        p.relative_to(rep).as_posix(): sha256(p)
        for base in roots.values()
        for p in sorted(base.glob("*.csv"))
        if p.name not in secondary and not p.name.endswith("-summary.csv")
    }
    results["max_abs_E02_difference"] = max(
        float(r["abs_delta_rmse"]) for r in read_table(rep / "estimators/e02-parity.csv")
    )
    write_json(rep / "audit.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    report(args.run_id, args.development_only)
