"""Independent checks of the full local grid, selection, paired effects and file receipts."""

import csv
import gzip
import math
import statistics
from collections import Counter, defaultdict
from io import TextIOWrapper
from pathlib import Path

import numpy as np

from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case

from .audit import parents, read
from .data import ART, REPORT, ROOT, canonical, read_inputs, read_json, sha256, write_json
from .design import boundaries, grid, select, transfer
from .maps import Maps
from .pilot import release_check


def tables(base, registry):
    """Verify table coverage and figure records against the method registry."""
    coverage = read_json(base / "coverage.json")
    for name in ("coverage.json", "figures.json"):
        for filename, h in read_json(base / name)["hashes"].items():
            assert sha256(base / filename) == h, filename
    assert coverage["method_count"] == len(registry["methods"])
    assert coverage["contrasts"] == len(registry["pairs"])
    cases = defaultdict(set)
    scores = {}
    aliases = registry["aliases"]
    for row in read(base / "per-case.csv"):
        case, ref, name = row["case"], row["reference"], row["method"]
        assert row["split"] in ("dev-v2", "audit-v2") and row["status"] == "ok"
        cases[row["split"]].add(case)
        key = case, ref, name
        assert key not in scores
        raw = float(row["raw_rgb_rmse"])
        assert raw > 0 and float(row["q"]) == float(row["rgb_rmse"]) / raw
        scores[key] = tuple(float(row[k]) for k in ("q", "rgb_rmse", "dim_rmse", "highlight_rmse"))
        assert all(math.isfinite(x) for x in scores[key])
    assert len(scores) == coverage["direct_rescores"] == coverage["predictions"] * 3
    fields = ("q", "rgb_rmse", "dim_rmse", "highlight_rmse")
    seen = set()
    grand = defaultdict(list)
    for r in read(base / "paired.csv"):
        case, reference, label = r["case"], r["reference"], r["contrast"]
        key = case, reference, label
        assert key not in seen
        seen.add(key)
        a, b = registry["pairs"][label]
        donors = b if isinstance(b, list) else [b]
        assert a == r["candidate"] and (
            r["baseline"] == "shuffle-mean" if isinstance(b, list) else r["baseline"] == b
        )
        candidate = scores[case, reference, a]
        controls = [scores[case, reference, k] for k in donors]
        for j, k in enumerate(fields):
            baseline = sum(values[j] for values in controls) / len(controls)
            assert (
                candidate[j] == float(r["candidate_" + k])
                and abs(baseline - float(r["baseline_" + k])) < 1e-12
            )
            assert abs(candidate[j] - baseline - float(r["delta_" + k])) < 1e-12
        if isinstance(b, list):
            assert min(v[0] for v in controls) == float(r["shuffle_min_q"])
            assert max(v[0] for v in controls) == float(r["shuffle_max_q"])
        grand[r["split"], reference, label].append((candidate[0], float(r["baseline_q"])))
    assert (
        len(seen)
        == coverage["rows"]["paired"]
        == coverage["observations"] * 3 * len(registry["pairs"])
    )
    totals = len(grand)
    for row in read(base / "gains.csv"):
        if (row["scope"], row["spp"], row["qa"]) != ("all", "0", "all"):
            continue
        pairs = grand.pop((row["split"], row["reference"], row["contrast"]))
        a, b = map(statistics.fmean, zip(*pairs))
        assert len(pairs) == len(cases[row["split"]]) == int(row["n"])
        assert abs(float(row["delta_q"]) - (a - b)) < 1e-12
        assert abs(float(row["gain_q"]) - 100 * (1 - a / b)) < 1e-10
        wins = sum(x < y - 1e-7 for x, y in pairs)
        losses = sum(x > y + 1e-7 for x, y in pairs)
        assert (wins, len(pairs) - wins - losses, losses) == tuple(
            int(row[k]) for k in ("win", "tie", "loss")
        )
    assert not grand
    n = 0
    for row in read(base / "hdr-saturation.csv"):
        n += 1
        assert (row["case"], row["reference"], row["method"]) in scores
        for tag in ("target", "raw"):
            assert int(row[tag + "_over_n"]) + int(row[tag + "_under_n"]) == 256**2
            assert int(row[tag + "_over_n"]) == int(row["both_over_n"]) + int(
                row[("input" if tag == "raw" else tag) + "_only_n"]
            )
        for region in (
            "raw_over",
            "raw_under",
            "target_over",
            "target_under",
            "both_over",
            "target_only",
            "input_only",
        ):
            assert bool(row[region + "_rgb_rmse"]) == bool(int(row[region + "_n"]))
    assert n == len(scores)
    return dict(
        cases={k: len(v) for k, v in cases.items()},
        score_rows=len(scores),
        hdr_rows=n,
        paired_rows=len(seen),
        grand_means=totals,
        methods=len(set(aliases.values())),
    )


def record(stage, entry, schedule, receipts):
    """Check an individual case archive against its schedule and receipt."""
    folder = ART / stage / entry["case"]
    assert sha256(folder / "receipt.json") == receipts["records"][entry["case"]]
    expected = dict(
        entry=entry, schedule_sha256=receipts["plan_sha256"], env=schedule["environment_sha256"]
    )
    r = read_case(folder, expected)
    allowed = {m["method"]: m for m in schedule["methods"]}
    assert len(allowed) == len(r["results"])
    for row in r["results"]:
        assert row["status"] == "ok"
        m = allowed.pop(row["method"])
        assert all(row[k] == v for k, v in m.items())
        assert set(row["scores"]) == {"mean", "A", "B"}
    assert not allowed
    for trace in r["traces"].values():
        assert all(math.isfinite(v) for row in trace for v in row.values() if isinstance(v, float))
    return r


def schedule(stage, lock):
    """Validate a stage's environment and its link to the selection lock."""
    path = REPORT / (stage + "-plan.json")
    plan = read_json(path)
    receipts = read_json(REPORT / (stage + "-receipts.json"))
    assert plan["environment_sha256"] == sha256(REPORT / "transfer-environment.json")
    assert receipts["plan_sha256"] == sha256(path)
    assert plan["expected"] == receipts["expected"] == len(plan["entries"]) * len(plan["methods"])
    assert len(receipts["records"]) == len(plan["entries"]) == (120 if stage == "audit" else 60)
    assert all(
        v["split"] == ("audit-v2" if stage == "audit" else "dev-v2") for v in plan["entries"]
    )
    if stage != "audit":
        assert lock["receipts"][stage] == sha256(REPORT / (stage + "-receipts.json"))
    return plan, receipts


def verify_grid(lock):
    """Reconstruct grid extensions and selections from development cases."""
    registry = read_json(REPORT / "selection.json")["registry"]
    finalists = {m["method"] for m in registry["methods"]}
    matched = {}
    tuning = []
    counts = {}
    steps = Counter()
    tmp = REPORT / "grid-cases.pending"
    dest = REPORT / "grid-cases.csv.gz"
    with (
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as output,
        TextIOWrapper(output, encoding="utf-8", newline="") as wrapper,
    ):
        writer = csv.writer(wrapper, lineterminator="\n")
        writer.writerow(
            [
                "stage",
                "case",
                "method",
                "step",
                "prediction_sha256",
                "status",
                "denoiser_s",
                "total_s",
                *[
                    ref + "_" + k
                    for ref in ("mean", "A", "B")
                    for k in ("q", "rgb_rmse", "raw_rgb_rmse")
                ],
            ]
        )
        for stage in ("grid", "boundary", "strength"):
            if stage == "grid":
                settings = grid()
            elif stage == "boundary":
                settings, why = boundaries(tuning)
                assert read_json(REPORT / "boundary.json") == dict(triggers=why, configs=settings)
                if not settings:
                    continue
            else:
                choices, settings = select(tuning)
            plan, receipts = schedule(stage, lock)
            assert plan["methods"] == settings
            counts[stage] = plan["expected"]
            stats = defaultdict(list)
            for entry in plan["entries"]:
                bundle = record(stage, entry, plan, receipts)
                steps[stage] += sum(len(v) for v in bundle["traces"].values())
                for m in bundle["results"]:
                    key = m["method"]
                    row = m["scores"]["mean"]
                    stats[key].append((row["q"], row["rgb_rmse"], m["denoiser_s"]))
                    if key in finalists:
                        matched[entry["case"], key] = m["prediction_sha256"], row["q"]
                    writer.writerow(
                        [
                            stage,
                            entry["case"],
                            key,
                            m["step"],
                            m["prediction_sha256"],
                            m["status"],
                            m["denoiser_s"],
                            m["total_s"],
                            *[
                                m["scores"][ref][k]
                                for ref in ("mean", "A", "B")
                                for k in ("q", "rgb_rmse", "raw_rgb_rmse")
                            ],
                        ]
                    )
            rows = []
            for m in settings:
                q, e, seconds = zip(*stats[m["method"]])
                assert len(q) == 60 and all(v is not None for v in q)
                rows.append(
                    dict(
                        m,
                        method=m["trajectory_id"],
                        n=60,
                        n_q=60,
                        expected=60,
                        mean_q=float(np.mean(q)),
                        mean_rgb_rmse=float(np.mean(e)),
                        mean_denoiser_seconds=float(np.mean(seconds)),
                    )
                )
            if stage != "strength":
                tuning.extend(rows)
    tmp.replace(dest)
    selected = transfer(choices, rows)
    assert selected == registry and choices == read_json(REPORT / "selection.json")["choices"]
    assert sha256(REPORT / "grid.csv") == read_json(REPORT / "selection.json")["grid_sha256"]
    for line, rec in zip(read(REPORT / "grid.csv"), tuning + rows, strict=True):
        for k, v in rec.items():
            assert line[k] == ("" if v is None else str(v)), (k, line[k], v)
    return matched, dict(
        grid_cases=counts, grid_trace_steps=dict(steps), grid_cases_sha256=sha256(dest)
    )


def check_maps(registry, lock, matched):
    """Check matched penalty maps and the replay of archived predictions."""
    recs = {
        p["id"]: p
        for p in read_json(REPORT / "split-seeds.json")["parents"]
        if p["split"] in ("dev-v2", "audit-v2")
    }
    db = {r["id"]: r for r in read_json(ROOT / "dataset.json")["layouts"] if r["id"] in recs}
    assert len(db) == 30
    counts = Counter()
    bytes_saved = 0
    max_gap = 0.0
    for stage in ("development", "audit"):
        plan, receipts = schedule(stage, lock)
        assert plan["lock_sha256"] == (
            lock["selection"] if stage == "development" else sha256(REPORT / "lock.json")
        )
        assert plan["methods"] == registry["methods"]
        for entry in plan["entries"]:
            key = entry["case"]
            bundle = record(stage, entry, plan, receipts)
            bytes_saved += bundle["bytes"]
            parent = entry["parent"]
            data, _ = read_inputs(recs[parent], entry["spp"], entry["repeat"], db[parent])
            maps = Maps(data)
            rows = {m["method"]: m for m in bundle["results"]}
            counts[stage + "_steps"] += sum(len(t) for t in bundle["traces"].values())
            if stage == "development":
                for method, m in rows.items():
                    if (key, method) in matched:
                        signature, q = matched.pop((key, method))
                        counts["grid_replayed"] += 1
                        counts["grid_exact"] += int(signature == m["prediction_sha256"])
                        max_gap = max(max_gap, abs(q - m["scores"]["mean"]["q"]))
                if (ART / "fixed-3" / key / "receipt.json").exists():
                    old = read_case(ART / "fixed-3" / key)
                    for item in old["results"]:
                        newer = rows[item["method"]]
                        counts["fixed_replayed"] += 1
                        counts["fixed_exact"] += int(
                            newer["prediction_sha256"] == item["prediction_sha256"]
                        )
                        max_gap = max(
                            max_gap, abs(newer["scores"]["mean"]["q"] - item["scores"]["mean"]["q"])
                        )
            c = digest(maps.conditioning("spatial", 15)[0])
            for label in ("fixed", "retuned"):
                for k in (2, 8):
                    tag = f"pool/{label}/k{k}/"
                    rho = rows[registry["aliases"][tag + "scalar"]]["rho"]
                    for v in (
                        "scalar",
                        "firefly",
                        "pooled",
                        "flat",
                        "histogram",
                        *[f"s{i}" for i in range(12026, 12031)],
                    ):
                        m = rows[registry["aliases"][tag + v]]
                        assert m["rho"] == rho and m["step"] == k and m["c_sha256"] == c
                        w = maps.weight(m["solver"], rho, m["alpha"], m["permutation"])
                        assert digest(w) == m["w_sha256"] and abs(m["w_mean"] - rho) < 1e-6
                        counts["weight_checks"] += 1
    assert not matched and counts["weight_checks"] == 7200 and counts["fixed_replayed"] == 1620
    assert max_gap < 1e-6
    return dict(counts, maximum_replay_delta_q=max_gap, full_prediction_archives_bytes=bytes_saved)


def main():
    """Verify the complete run against its frozen selection and execution environment."""
    release_check()
    lock = read_json(REPORT / "lock.json")
    assert lock["selection"] == sha256(REPORT / "selection.json")
    assert lock["environment"] == sha256(REPORT / "transfer-environment.json")
    env = read_json(REPORT / "transfer-environment.json")
    for name, expected in env["source"].items():
        assert sha256(Path(name)) == expected, name
    assert read_json(REPORT / "dataset-audit.json")["test_manifest_sha256"] == sha256(
        REPORT / "reserved-manifest.json"
    )
    assert (
        sha256(ROOT / "dataset.json") == read_json(REPORT / "audit-inputs.json")["dataset_sha256"]
    )
    # Rebuild the scene identity checks from the original
    # split plan, independently of the method results.
    assert canonical(parents(read_json(REPORT / "split-seeds.json"))) == canonical(
        read_json(REPORT / "parent-checks.json")
    )
    registry = read_json(REPORT / "method-registry.json")
    assert registry == read_json(REPORT / "selection.json")["registry"]
    matched, grid_summary = verify_grid(lock)
    print(grid_summary, flush=True)
    result = tables(REPORT, registry)
    assert result["cases"] == {"dev-v2": 60, "audit-v2": 120}
    print(result, flush=True)
    audit = check_maps(registry, lock, matched)
    print(audit, flush=True)
    write_json(
        REPORT / "verification.json",
        dict(
            **result,
            **audit,
            **grid_summary,
            code=sha256(Path(__file__)),
            coverage=sha256(REPORT / "coverage.json"),
            figures=sha256(REPORT / "figures.json"),
        ),
    )


if __name__ == "__main__":
    main()
