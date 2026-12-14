"""Final independent checks of E03 deliverables, links, keys, traces and report hashes."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file
from admmdenoising.studies.pilot_checkpoints.run import require_hash

from .analysis import take
from .maps import halves
from .report import output_groups, source_hashes
from .run import lock_check, paths
from .score import read_table


def links(paths):
    """Check local report links and Markdown section anchors."""
    checked = 0
    for file in paths:
        content = file.read_text(encoding="utf-8")
        for url in re.findall(r"\]\(([^()\n]+)\)", content):
            if "://" in url:
                continue
            path, _, anchor = url.partition("#")
            dest = file.parent / path if path else file
            assert dest.exists(), (file, url)
            if anchor and dest.suffix == ".md":
                text = dest.read_text(encoding="utf-8")
                headings = re.findall(r"^#+ (.*)$", text, re.MULTILINE)
                slugs = [re.sub("[^a-z0-9 -]", "", x.lower()).replace(" ", "-") for x in headings]
                assert f'id="{anchor}"' in text or anchor in slugs, (file, url)
            checked += 1
    return checked


def check_estimator_controls(rep, plan):
    """Validate split-sample evidence and matched estimator controls."""
    est = rep / "estimators"
    checks = Counter()
    for r in read_table(est / "split-checks.csv"):
        u, v = json.loads(r["U"]), json.loads(r["V"])
        i, j = halves(len(u) + len(v))
        assert u == list(i) and v == list(j)
        assert (r["model"] == "oidn") == ("proxy" in r["proxy"])
        checks["partition_checks"] += 1
    cases = defaultdict(list)
    for r in read_table(est / "timing.csv"):
        assert r["uses_reference"] == "False" and not r["map_reference"]
        cases[r["case"], r["setting"]].append(r)
    assert len(cases) == 30 * 9
    for (_, sid), rows in cases.items():
        assert len(rows) == len({r["control"] for r in rows}) == 44
        assert len({r["direct_id"] for r in rows}) == len({r["conditioning"] for r in rows}) == 1
        checks["fixed_conditioning"] += 1
        by = {r["control"]: r for r in rows}
        k = int(by["scalar"]["step"])
        for name in ("scalar", "firefly"):
            assert by[name]["weight_id"] == by[name + "-plus2"]["weight_id"]
            assert int(by[name + "-plus2"]["calls"]) == int(by["split-advantage"]["calls"]) == k + 2
            checks["extra_call_controls"] += 1
    for r in read_table(est / "weights.csv"):
        rho = plan["estimators"]["settings"][r["setting"]][2]
        wmin, wmax, mean = map(float, (r["weight_min"], r["weight_max"], r["weight_mean"]))
        assert rho * 0.1 - 1e-6 <= wmin <= mean <= wmax <= rho * 1.9 + 1e-6
        if "one-sided" in r["control"]:
            assert wmin == rho
        elif "sparse-mean" not in r["control"]:
            assert abs(mean - rho) < 1e-6
        checks["penalties"] += 1
    for r in read_table(est / "map-diagnostics.csv"):
        assert 0 <= float(r["score_min"]) <= float(r["score_max"]) <= 1
        checks["score_bounds"] += 1
    return dict(checks)


def alias_check(art, audit):
    # The original scorer and one stand-alone legacy audit are optional on a fresh run.
    """Check shared score receipts against the original archived evidence."""
    count = 0
    for case in audit["score_receipts"]:
        for source in ("scores", "legacy-audit"):
            previous = art / source / case / "receipt.json"
            if previous.is_file():
                original = read_json(previous)["hashes"]
                assert original == read_json(art / "scores-v2" / case / "receipt.json")["hashes"]
                count += len(original)
    return count


def overlap(rep):
    """Cross-check estimator, conditioning, strength and oracle comparator identities."""
    by_key = {}
    for row in read_table(rep / "estimators/per-case.csv"):
        if row["control"] in (
            "direct",
            "scalar",
            "firefly",
            "variance",
            "variance-firefly",
            "pooled-relative",
        ) or (row["control"].startswith("shuffle-") and "sparse" not in row["control"]):
            by_key[
                row["case"], row["setting"], row["reference"], row["conditioning"], row["control"]
            ] = row
    counts = Counter()
    for file in [rep / "per-case.csv", rep / "oracle/per-case.csv"]:
        for row in read_table(file):
            key = row["case"], row["setting"], row["reference"], row["conditioning"], row["solver"]
            if key in by_key:
                old = by_key[key]
                assert all(
                    row[k] == old[k]
                    for k in ("q", "rgb_rmse", "prediction_id", "weight_id", "direct_id", "step")
                )
                counts[row["section"]] += 1
            elif row["section"] == "oracle":
                assert row["uses_reference"] == "True"
    assert counts["oracle"] == 12 * 9 * 2 * 11
    return dict(counts)


def summary_check(root):
    """Recompute summary measurements from the individual observation rows."""
    grouped = defaultdict(list)
    for r in read_table(root / "per-case.csv"):
        assert (
            r["status"] == "ok" and float(r["raw_rgb_rmse"]) > 0 and r["zero_raw_error"] == "False"
        )
        assert abs(float(r["q"]) - float(r["rgb_rmse"]) / float(r["raw_rgb_rmse"])) < 1e-13
        if r["section"] == "oracle":
            assert r["map_reference"] != r["reference"] and r["split"] == "legacy"
            assert ("/oracle/" in r["prediction_path"]) == (r["uses_reference"] == "True")
        else:
            assert not r["map_reference"] and r["uses_reference"] == "False"
        grouped[r["split"], r["reference"], r["section"], r["setting"], r["control"]].append(
            float(r["q"])
        )
    n = 0
    for r in read_table(root / "summary.csv"):
        if r["spp"] != "all" or r["family"] != "all" or "shuffle-mean" in r["control"]:
            continue
        group = grouped[r["split"], r["reference"], r["section"], r["setting"], r["control"]]
        assert len(group) == int(r["n"]) and abs(fmean(group) - float(r["q"])) < 1e-13
        n += 1
    assert len(grouped) == n
    for r in read_table(root / "gains.csv"):
        assert int(r["wins"]) + int(r["losses"]) + int(r["ties"]) == int(r["n"])
        q, b = float(r["candidate_q"]), float(r["baseline_q"])
        assert abs(100 * (1 - q / b) - float(r["gain_pct_q"])) < 1e-10
    traces = defaultdict(list)
    clip, neg, high = 0.0, 0.0, 0.0
    for r in read_table(root / "traces.csv"):
        traces[r["case"], r["trajectory"]].append(int(r["step"]))
        for k in (
            "primal_rms",
            "dual_rms",
            "x_change_rms",
            "z_change_rms",
            "u_change_rms",
            "denoiser_seconds",
        ):
            assert math.isfinite(float(r[k]))
        clip = max(clip, float(r["clipped"] or 0))
        neg = max(neg, float(r["negative"]))
        high = max(high, float(r["above_white"] or 0))
    assert all(t == list(range(1, len(t) + 1)) for t in traces.values())
    return dict(
        overall_summary_checks=n,
        unique_traces_in_file=len(traces),
        max_clip=clip,
        max_negative_input=neg,
        max_above_white=high,
    )


def main():
    """Audit cross-section identities, documentation and final evidence digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    art, rep = paths(args.run_id)
    audit = read_json(rep / "audit.json")
    plan = read_json(rep / "run.json")
    assert not audit["preview"] and audit["source_hashes"] == source_hashes()
    h = require_hash(rep / "run.json", audit["run_sha256"])
    lock_check(rep, h, audit["estimator_manifest_sha256"])
    for path, v in plan["source_sha256"].items():
        require_hash(Path(path), v)
    for rel, v in audit["table_sha256"].items():
        require_hash(rep / rel, v)
    replay = read_json(rep / "replay.json")
    assert replay["run_sha256"] == h and len(replay["cases"]) == 3
    assert sum(v["exact_oracle"] for v in replay["cases"]) == 16
    assert sum(v["reuse_predictions"] for v in replay["cases"]) == 132
    figures = read_json(rep / "figures.json")
    for entry in figures["figures"]:
        p = Path(entry["path"])
        require_hash(p, entry["sha256"])
        with Image.open(p) as image:
            image.verify()
    # An unfinished scoring job could leave a mixture of old
    # and new receipts, even if all expected files exist.
    assert not (art / "running.lock").exists() and len(audit["score_receipts"]) == 30
    for case, digest in audit["score_receipts"].items():
        require_hash(art / "scores-v2" / case / "receipt.json", digest)
    checks = check_estimator_controls(rep, plan)
    alias_rows = overlap(rep)
    repeated_files = alias_check(art, audit)
    roots = output_groups(rep)
    tables = {name: summary_check(folder) for name, folder in roots.items()}
    validity = list(read_table(rep / "estimators/validity.csv"))
    aux = dict(
        negative_luminance_samples=sum(int(r["negative_samples"]) for r in validity),
        max_ess_identity=max(float(r["ess_identity"]) for r in validity),
        max_half_mean_difference=max(
            float(r["half_mean_max_abs"]) for r in read_table(rep / "estimators/split-checks.csv")
        ),
    )
    docs = list(rep.parent.rglob("*.md")) + [Path("report/EXPERIMENT_ROADMAP.md")]
    code = list(Path(__file__).parent.glob("*.py")) + [
        Path("tests/studies/sample_statistics/test_sample_statistics.py"),
        Path("tests/studies/sample_statistics/test_analysis.py"),
        Path("configs/protocols/sample_statistics.json"),
        Path("configs/protocols/sample_estimators.json"),
    ]
    hashes = {
        p.as_posix(): sha256(p)
        for p in [*code, *rep.rglob("*.csv"), *rep.rglob("*.json"), *rep.rglob("*.png")]
        if p.name != "verification.json"
    }
    for name in ("estimators", "oracle", "core"):
        root = roots[name]
        results = dict(
            run_sha256=h,
            manifest_sha256=audit["estimator_manifest_sha256"],
            development_lock_sha256=audit["lock_sha256"],
            coverage=audit["scores_by_section_and_split"],
            total_checks=audit["totals"],
            paired_and_summary=audit["reports"],
            tests=tables,
            estimator_controls=checks,
            diagnostics=aux,
            independent_replay=replay["cases"],
            verified_shared_rows=alias_rows,
            duplicate_score_files_checked=repeated_files,
            max_abs_E02_difference=audit["max_abs_E02_difference"],
            missing=0,
            failed=0,
            figure_files=len(figures["figures"]),
            verified_files=hashes,
        )
        write_json(root / "verification.json", results)
    checked = links(docs)
    results.update(local_links_checked=checked)
    write_json(rep / "verification.json", results)
    print("Verified", len(hashes), "files,", checked, "local links.", checks, aux)


if __name__ == "__main__":
    main()
