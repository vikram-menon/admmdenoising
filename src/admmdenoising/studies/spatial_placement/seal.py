"""Seal complete split evidence and check the fixed transfer before any test read."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    SRC,
    canonical,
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
    GROUPS,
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
    comparisons,
    gate,
    guarded,
    hashes,
    progress,
    transfer_spec,
    validate_lock,
    verify_files,
)
from .replay import replica


def check_panels(folder, split):
    # Rebuild order from paired.csv rather than the figure script's per-case lookup.
    """Verify the plotted effects and chosen examples against their score rows."""
    grouped = defaultdict(dict)
    for r in read_rows(folder / "paired.csv.gz"):
        if r["reference"] == "mean":
            grouped[r["contrast"], r["case"]][int(r["training_seed"])] = float(r["q_delta"])
    choices = list(read_rows(folder / "crop-selection.csv"))
    expected = ["spatial/P/" + ("shift" if split == DEV else "shift-64-64"), "uniform/flat/R"]
    check(
        len(choices) == 6 and {r["contrast"] for r in choices} == set(expected),
        "Expected two panels",
    )
    for contrast in expected:
        rank = sorted(
            (sum(x[s] for s in SEEDS) / 3, c) for (key, c), x in grouped.items() if key == contrast
        )
        chosen = [r for r in choices if r["contrast"] == contrast]
        # Both splits have an even number of cases. Choose the lower middle rank to display an
        # actual measured case.
        for r, i in zip(chosen, (0, len(rank) // 2 - 1, len(rank) - 1), strict=True):
            d, c = rank[i]
            seed = min(SEEDS, key=lambda s: abs(grouped[contrast, c][s] - d))
            fit = grouped[contrast, c][seed]
            realizations = [
                contrast.rsplit("/", 1)[0] + "/" + k for k in replica(contrast.split("/")[-1])
            ]
            key = min(realizations, key=lambda k: abs(grouped[k, c][seed] - fit))
            check(
                int(r["rank"]) == i + 1
                and c == r["case"]
                and int(r["training_seed"]) == seed
                and abs(float(r["fit_delta"]) - fit) <= 1e-9
                and abs(float(r["case_delta"]) - d) <= 1e-9
                and abs(float(r["shown_delta"]) - grouped[key, c][seed]) <= 1e-9
                and key.split("/")[-1] == r["realization"]
                and int(r["box"]) == 64
                and all(0 <= int(r[t]) <= 192 for t in ("x0", "y0")),
                "Panel selection",
            )
    points = {r["contrast"]: r for r in read_rows(folder / "plot-data.csv")}
    check(len(points) == len(comparisons(split)), "Plotted contrasts")
    for r in read_rows(folder / "effects.csv"):
        if r["reference"] == "mean" and r["training_seed"] == "mean" and r["spp"] == "both":
            point = points[r["contrast"]]
            check(all(r[k] == v for k, v in point.items() if k != "file"), "Plot interval")
    return dict(panels=2, crops=len(choices), plotted=len(points))


def split_verification(split):
    """Check replay, coverage and panel evidence for a completed split."""
    run = checked_run()
    if split == TEST:
        gate()
    check(split in ROLES, split)
    f = OUT / split
    suite = read_json(OUT / "tests.json")
    verify_files(suite["files"])
    check(suite["passed"] and not suite["failed"] and not suite["skipped"], "Regression tests")
    cov = read_json(f / "coverage.json")
    plan = CFG["expected"][split]
    ev = read_json(f / "rescore.json")["verified"]
    replay = read_json(f / "replay.json")
    stats = read_json(f / "analysis.json")
    plots = read_json(f / "figures.json")
    parity = read_json(f / "parity.json")
    verify(f / "parity.json", read_json(f / "parity.pin")["digest"])
    check(
        len(parity["observations"]) == 2
        and all(
            len(v["comparisons"]) == (25 if split == DEV else 13) for v in parity["observations"]
        )
        and parity["fresh"]["comparisons"]
        and parity["parity_only"],
        "Missing smoke replay",
    )
    for name, doc in (("verify", ev), ("stats", stats), ("replay", replay), ("figures", plots)):
        verify(source_file(f"e12_{name}.py"), doc["source"])
    verify_files(ev["blocks"])
    for key, h in ev["receipts"].items():
        verify(WORK / split / key / "receipt.json", h)
    for doc in (stats, plots, cov):
        verify_files(doc["files"])
    verify(f / "analysis.json", replay["analysis"])
    verify(f / "coverage.json", stats["coverage"])
    expected = len(comparisons(split)) * 3 * plan["pairs"]
    check(
        replay["paired"] == stats["total_pairs"] == expected
        and stats["pairs_per_contrast_reference"] == plan["pairs"]
        and cov["scores"] == ev["scores"] == plan["scores"] == replay["case_scores"]
        and cov["predictions"] == plan["predictions"] == cov["reused"] + cov["new"]
        and ev["new"] == cov["new"]
        and ev["reused"] == cov["reused"]
        and not cov["missing"]
        and not cov["duplicate_keys"]
        and max(replay["max_discrepancy"].values()) <= 1e-9
        and max(ev["independent_max"].values()) <= 1e-9
        and len(stats["parents"]) == plan["parents"],
        "Incomplete",
    )
    panels = check_panels(f, split)
    paths = [p for p in f.iterdir() if p.is_file() and p.name != "verification.json"]
    policy = dict(
        id=ID,
        split=split,
        complete=True,
        files=hashes(paths),
        tests=sha256(OUT / "tests.json"),
        run=sha256(OUT / "run.json"),
        methods=ROLES[split],
        comparisons=comparisons(split),
        source=sha256(Path(__file__)),
        coverage=cov,
        paired=expected,
        paired_coverage=1.0,
        parity_calls_excluded=parity["total_calls"],
        parity_exact=parity["exact"],
        max_pixel_metric_error=max(ev["independent_max"].values()),
        max_effect_error=max(replay["max_discrepancy"].values()),
        plots=panels,
        transfer_contrasts=XFER,
        selection="Fixed, no tuning",
        numerical_tolerance=1e-9,
    )
    dest = f / "verification.json"
    if not dest.exists():
        immutable(dest, dict(utc=now(), command=sys.orig_argv, **policy))
    check(all(read_json(dest)[k] == v for k, v in policy.items()), "Changed split verification")
    print(
        split,
        "verified",
        cov["predictions"],
        cov["scores"],
        expected,
        panels,
        sha256(dest),
        flush=True,
    )


def freeze():
    """Bind verified development results to the prespecified transfer comparisons."""
    run = checked_run()
    check(not ACCESS.exists() or LOCK.exists(), "Cannot recreate lost freeze")
    split_verification(DEV)
    spec = transfer_spec(run)
    if not LOCK.exists():
        check(
            not ACCESS.exists()
            and not (OUT / TEST).exists()
            and not LOCK.with_suffix(".sha256").exists(),
            "Unexpected pre-freeze files",
        )
        evidence = [p for p in (OUT / DEV).iterdir() if p.is_file()]
        code = {
            **run["sources"],
            **hashes(
                [
                    *Path(__file__).parent.glob("*.py"),
                    Path("tests/studies/spatial_placement/test_analysis.py"),
                    Path("scripts/e12_tests.py"),
                    source_file("e09s_cpu.py"),
                    source_file("e09_tables.py"),
                ]
            ),
        }
        cov = read_json(OUT / DEV / "coverage.json")
        elapsed = sum(read_json(OUT / DEV / (b + "-block.json"))["elapsed_s"] for b in ("A", "B"))
        used = sum(read_json(OUT / DEV / (b + "-block.json"))["bytes"] for b in ("A", "B"))
        budget = progress("development freeze", 5040, 7200, elapsed, used, remaining=2160)
        lock = dict(
            utc=now(),
            command=sys.orig_argv,
            spec=spec,
            development=hashes(evidence + [OUT / "tests.json"]),
            selection_sha256=canonical(spec["configurations"]),
            code=code,
            progress=budget,
            development_reuse=cov["reused_by_source"],
            remaining="C, verification, reporting, handoff",
        )
        validate_lock(lock, spec)
        h = immutable(LOCK, lock)
        with LOCK.with_suffix(".sha256").open("x", encoding="ascii") as f:
            f.write(h + "\n")
    h = verify(LOCK, LOCK.with_suffix(".sha256").read_text().strip())
    validate_lock(read_json(LOCK), spec)
    print("Frozen", h, read_json(LOCK)["utc"], "access logged", ACCESS.exists(), flush=True)


def main():
    """Dispatch split verification or publication of the transfer lock."""
    (action,) = sys.argv[1:]
    if action == "freeze":
        freeze()
    elif action == "access":
        print("Authorized E12 test access", gate(record=True), flush=True)
    else:
        split_verification(action)


if __name__ == "__main__":
    guarded(main)
