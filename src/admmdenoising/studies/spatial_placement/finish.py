"""Cross-split checks after scoring. Never pool the two estimates or select a method."""

import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    check,
    immutable,
    now,
    read_json,
    read_rows,
    sha256,
    verify,
)

from .design import (
    ACCESS,
    CFG,
    DEV,
    ID,
    LOCK,
    OUT,
    REFS,
    ROLES,
    SEEDS,
    TEST,
    WORK,
    XFER,
    checked_run,
    gate,
    guarded,
    hashes,
    verify_files,
)
from .seal import split_verification
from .stats import label, primary
from .transfer import H, R, prepare


def textfile(path, body):
    """Write normalized report text with a final newline."""
    data = (body.strip() + "\n").encode("utf8")
    if not path.exists():
        path.write_bytes(data)
    check(path.read_bytes() == data, path)


def check_archive_scores():
    """Match reused predictions to historical scores and track maximum deviations."""
    fields = (
        "q",
        "rgb_rmse",
        "raw_rgb_rmse",
        "dim_rmse",
        "dim_bias",
        "highlight_rmse",
        "eligible_highlights",
        "lost_highlights",
        "persistent_pos",
        "persistent_neg",
        "new_neg",
        "new_pos",
        "output_neg",
        "output_pos",
        "excess_neg",
        "excess_pos",
    )

    def index(r):
        """Distinguish case, fit, conditioning, physical array and scoring reference."""
        return r["case"], r["training_seed"], r["conditioning"], r["array"], r["reference"]

    wanted = {
        index(r): r for r in read_rows(OUT / TEST / "per-case.csv.gz") if r["cached"] == "True"
    }
    size = len(wanted)
    counts, errors = Counter(), Counter()
    for root in (R / TEST, H):
        if root == H and not any(r["source"] == H.name for r in wanted.values()):
            continue
        for r in read_rows(root / "per-case.csv.gz"):
            if (root == H and r.get("arm") != "P") or (
                root != H and r["group"] not in ("mixed-spatial/single", "mixed-uniform/single")
            ):
                continue
            k = index(r)
            if k not in wanted and root == H:
                continue
            row = wanted.pop(k)
            check(
                r["run"] == row["source"]
                and all(
                    row[m] == r[m]
                    for m in (
                        "prediction",
                        "archive_sha256",
                        "prediction_sha256",
                        "input_digest",
                        "model_sha256",
                        "target_sha256",
                    )
                ),
                k,
            )
            for m in fields:
                diff = abs(float(r[m]) - float(row[m]))
                check(diff <= 1e-9, (m, diff))
                errors[m] = max(errors[m], diff)
            counts[r["run"]] += 1
    check(not wanted and sum(counts.values()) == size, "Missing cache scores")
    return dict(compared=dict(counts), max_difference=dict(errors))


def check_transfer():
    """Match transferred contrasts across splits without combining their estimates."""
    index = {}
    for split in (DEV, TEST):
        index[split] = {
            (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
            for r in read_rows(OUT / split / "effects.csv")
            if r["transfer"] == "True"
        }
    keys = set()
    for r in read_rows(OUT / "transfer.csv"):
        k = r["contrast"], r["reference"], r["spp"], r["training_seed"]
        check(k not in keys and k[0] == label(*XFER[int(r["order"]) - 1]), k)
        keys.add(k)
        for split, prefix in ((DEV, "dev_"), (TEST, "test_")):
            v = index[split][k]
            check(all(v[m[len(prefix) :]] == z for m, z in r.items() if m.startswith(prefix)), k)
        for metric in ("q", "e"):
            a, b = (float(index[s][k][metric + "_delta"]) for s in (DEV, TEST))
            # Track exact sign flips separately from reversals large enough to exceed the tie
            # tolerance on both splits.
            check(
                r[metric + "_sign_change"] == str(np.sign(a) != np.sign(b))
                and r[metric + "_direction_change"]
                == str(np.sign(a) * (abs(a) > 1e-7) != np.sign(b) * (abs(b) > 1e-7)),
                k,
            )
    check(set(index[DEV]) == keys == set(index[TEST]) and len(keys) == 216, "Transfer grid")
    return len(keys)


def figures():
    """Reconcile both figure manifests with the referenced files."""
    entries = {}
    lines = [
        "# E12 figures",
        "",
        "In the effect plots positive gain favors the first method. The interval bars come from 10,000 paired parent draws. The crops use the opposite sign convention because they show the difference in q. Negative Δq favors the first method. The ranking uses the whole image. The yellow box locates the 64 × 64 region of greatest absolute change in squared luminance error between the two displayed fits at the same seed.",
        "",
        "All RGB previews use linear Reinhard at unit exposure followed by sRGB. The absolute luminance error scale runs from 0 to 0.10. Weights share the 0.05 to 0.95 scale. Display saturation has no effect on the linear measurements. The development shift panel shows the translation nearest the displayed fit’s average shift effect. The test panel uses the fixed diagonal shift.",
        "",
    ]
    for s in (DEV, TEST):
        m = read_json(OUT / s / "figures.json")
        verify_files(m["files"])
        entries[s] = m["figures"]
        lines.extend(
            [
                "## " + ("Development only" if s == DEV else "Exploratory reuse of the E10 scenes"),
                "",
                f"[Plot values]({s}/plot-data.csv) · [Crop IDs, ranks, coordinates and differences]({s}/crop-selection.csv) · [Checksums]({s}/figures.json)",
                "",
            ]
        )
        for f in entries[s]:
            title = f["title"]
            if "crops" in f["file"]:
                title = (
                    "Spatial pooled vs " + ("mean shift" if s == DEV else "diagonal shift")
                    if "spatial" in f["file"]
                    else "Uniform flat vs native relative residual"
                )
            lines.extend([f"### {title}", "", f"![{title}]({s}/{f['file']})", ""])
    textfile(OUT / "FIGURES.md", "\n".join(lines))
    immutable(OUT / "figures.json", dict(figures=entries, index=sha256(OUT / "FIGURES.md")))


def fmt(v, d=2, signed=False):
    """Format a report value with optional direction and fixed precision."""
    return format(float(v), ("+" if signed else "") + "." + str(d) + "f")


def ci(r, k, d=2):
    """Render the requested effect and its paired interval."""
    return (
        fmt(r[k], d, True)
        + " ["
        + fmt(r[k + "_lo"], d, True)
        + ", "
        + fmt(r[k + "_hi"], d, True)
        + "]"
    )


def details():
    """Collect regional outcomes and per-scene breakdowns for the detailed report."""
    lines = [
        "# E12 paired estimates",
        "",
        "Each row compares the first method with the second at fixed conditioning. Gains use the baseline mean as the denominator. Positive gains and negative error differences favor the first method. Brackets give 95% paired parent bootstrap intervals conditional on the three fits. The primary target is the per-pixel mean of the two references. The scene counts use a tie tolerance of 10⁻⁷. All six test contrasts were fixed before transfer.",
        "",
        "P uses geometry-filtered sample statistics. Flat uses the same sample statistic with box pooling. R uses the native relative residual from the first output. S uses a constant penalty and F uses sample dominance. The translations wrap in pixels in (dy, dx) order. In development, shift, shuffle and smooth denote means over the three prescribed realizations. Only the exact diagonal shift and shuffle 12026 transfer.",
        "",
    ]
    for split, title in (
        (DEV, "Development only · ten scenes"),
        (TEST, "Exploratory test reuse · twenty scenes"),
    ):
        f = OUT / split
        lines += [
            "## " + title,
            "",
            f"[All effects]({split}/effects.csv) · [Regional effects and intervals]({split}/regional.csv) · [Every parent]({split}/by-parent.csv.gz) · [Families]({split}/by-family.csv.gz) · [Reference sensitivity]({split}/reference-sensitivity.csv)",
            "",
        ]
        rows = list(read_rows(f / "effects.csv"))
        main = [r for r in rows if r["reference"] == "mean" and primary(r)]
        regs = {
            r["contrast"]: r
            for r in read_rows(f / "regional.csv")
            if r["reference"] == "mean" and primary(r)
        }
        for kind in ("placement", "information"):
            lines += [
                "### " + ("Placement" if kind == "placement" else "Information and controls"),
                "",
                "| Conditioning / first / second | q first | q second | Δq | q gain (%) | W / T / L | e first | e second | Δe | e gain (%) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in main:
                if r["kind"] != kind:
                    continue
                record = [r["contrast"]]
                for k, d in [("q", 5), ("e", 7)]:
                    record += [
                        fmt(r[k + "_candidate"], d),
                        fmt(r[k + "_baseline"], d),
                        ci(r, k + "_delta", d),
                        ci(r, k + "_gain"),
                    ]
                    if k == "q":
                        record.append(" / ".join(r["q_" + n] for n in ("wins", "ties", "losses")))
                lines.append("| " + " | ".join(record) + " |")
            lines.append("")
        wanted = [label(*x) for x in XFER]
        if split == DEV:
            wanted = [
                "spatial/P/shift",
                "spatial/P/shuffle",
                "spatial/P/flip",
                "spatial/P/smooth",
                *wanted,
            ]
        lines += [
            "### Sampling and fit sensitivity",
            "",
            "Cells give q gains in percent. A and B rebuild the raw denominator and masks with each reference separately.",
            "",
            "| Comparison | 8 spp | 32 spp | Fit 62026 | Fit 62027 | Fit 62028 | A | B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        lookup = {(r["contrast"], r["reference"], r["spp"], r["training_seed"]): r for r in rows}
        for k in wanted:
            units = (
                [("mean", "8", "mean"), ("mean", "32", "mean")]
                + [("mean", "both", str(s)) for s in SEEDS]
                + [(r, "both", "mean") for r in ("A", "B")]
            )
            lines.append(
                "| "
                + k
                + " | "
                + " | ".join(fmt(lookup[k, *u]["q_gain"], 2, True) for u in units)
                + " |"
            )
        lines += [
            "",
            "### Regional changes",
            "",
            "Positive differences indicate larger errors or more affected pixels. Counts sum distinct renders after averaging map and fit replicates. Fractions reflect that averaging. Bias retains its sign.",
            "",
            "| Comparison | Dim RMSE | Dim bias | Highlight RMSE | Lost highlights | New bright | New dark | Total bright | Total dark |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in wanted:
            fields = [
                "dim_rmse",
                "dim_bias",
                "highlight_rmse",
                "lost_highlights",
                "new_pos",
                "new_neg",
                "output_pos",
                "output_neg",
            ]
            lines.append(
                "| "
                + k
                + " | "
                + " | ".join(
                    fmt(regs[k][m + "_delta"], 7 if i < 3 else 2, True)
                    for i, m in enumerate(fields)
                )
                + " |"
            )
        lines += [
            "",
            "### Scene differences in q",
            "",
            "Negative entries favor the first arm. Parent scores include all three fits, both sample counts and all three render repeats.",
            "",
        ]
        wanted = (["spatial/P/shift"] if split == DEV else []) + [label(*x) for x in XFER]
        values = {
            (r["parent"], r["contrast"]): r["q_delta"]
            for r in read_rows(f / "by-parent.csv.gz")
            if primary(r) and r["reference"] == "mean"
        }
        lines.extend(["| Parent | " + " | ".join(wanted) + " |", "|---|" + "---:|" * len(wanted)])
        for p in sorted({k[0] for k in values}):
            lines.append(
                "| " + p + " | " + " | ".join(fmt(values[p, k], 5, True) for k in wanted) + " |"
            )
        lines.append("")
    textfile(OUT / "TABLES.md", "\n".join(lines))


def finalize():
    """Require accepted split evidence and archive agreement before recording completion."""
    digest = gate()
    run = checked_run()
    prepare(run)
    coverage, checks = {}, {}
    for s in (DEV, TEST):
        split_verification(s)
        folder = OUT / s
        v = read_json(folder / "verification.json")
        verify_files(v["files"])
        coverage[s] = read_json(folder / "coverage.json")
        checks[s] = dict(
            verification=sha256(folder / "verification.json"),
            paired_coverage=v["paired_coverage"],
            max_pixel_metric_error=v["max_pixel_metric_error"],
            max_effect_error=v["max_effect_error"],
            parity_exact=v["parity_exact"],
            parity_calls_excluded=v["parity_calls_excluded"],
            plots=v["plots"],
        )
    count = check_transfer()
    cache = check_archive_scores()
    figures()
    details()
    immutable(
        OUT / "coverage.json", dict(by_split=coverage, expected=CFG["expected"], missing=[], id=ID)
    )
    stages = {}
    for k in "ABC":
        s = TEST if k == "C" else DEV
        block = read_json(OUT / s / (k + "-block.json"))
        stages[k] = {m: block[m] for m in ("elapsed_s", "new", "reused", "bytes", "utc")}
    if not (OUT / "failures.json").exists():
        immutable(OUT / "failures.json", [])
    inputs = [
        OUT / n
        for n in (
            "run.json",
            "run-sha256.json",
            "tests.json",
            "failures.json",
            "coverage.json",
            "transfer.csv",
            "TABLES.md",
            "figures.json",
            "FIGURES.md",
            "transfer-lock.sha256",
        )
    ]
    inputs += [
        LOCK,
        ACCESS,
        OUT / DEV / "verification.json",
        OUT / TEST / "verification.json",
        source_file("e12_transfer.py"),
        source_file("e12_finish.py"),
    ]
    log = read_json(OUT / "failures.json")
    t_lock = read_json(LOCK)["utc"]
    t_access = read_json(ACCESS)["utc"]
    check(
        read_json(OUT / DEV / "verification.json")["utc"]
        <= t_lock
        < t_access
        < read_json(OUT / TEST / "parity.json")["utc"]
        <= read_json(OUT / TEST / "verification.json")["utc"],
        "Chronology",
    )
    proof = dict(
        id=ID,
        classification="Supplementary, exploratory reuse of the 20 E10 scenes",
        complete=True,
        protocol=run["protocol"],
        freeze=t_lock,
        access=t_access,
        lock=digest,
        transfer_rows=count,
        selection=CFG["selection"],
        test_roles=ROLES[TEST],
        accepted_contrasts=XFER,
        by_split=checks,
        stages=stages,
        cache_score_recheck=cache,
        tests=read_json(OUT / "tests.json")["passed"],
        failed_attempts=len(log),
        unresolved=[],
        source_note="E10 scalar C verified from its registered sigma, missing array digest by design. "
        "E12 checks the scalar and records the broadcast FP32 digest.",
        files=hashes(inputs),
    )
    p = OUT / "verification.json"
    if not p.exists():
        immutable(p, dict(verified_utc=now(), command=sys.orig_argv, **proof))
    prior = read_json(p)
    check(all(prior[k] == v for k, v in proof.items()), "Verification changed")
    print("E12 complete matrix", digest, cache, checks, flush=True)


if __name__ == "__main__":
    guarded(finalize)
