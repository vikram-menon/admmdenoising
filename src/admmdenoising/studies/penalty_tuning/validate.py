"""Close a numerical split only after independent scores, tables and figure checks."""

import sys
from collections import Counter
from statistics import fmean

import numpy as np
from PIL import Image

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
    ORDER,
    OUT,
    SEEDS,
    SETTINGS,
    TEST,
    checked_run,
    guarded,
    hashes,
    verify_files,
)
from .select import independent


def illustration_checks(folder, split, methods):
    """Check figure identities and independently recover the example rankings."""
    manifest = read_json(folder / "figures.json")
    verify_files(manifest["files"])
    verify(source_file("e13_figures.py"), manifest["source"])
    count = 3 if split == DEV or len(methods) == 4 else 2
    check(len(manifest["figures"]) == count, "Figure count")
    for rec in manifest["figures"]:
        p = folder / rec["file"]
        verify(p, rec["sha256"])
        with Image.open(p) as im:
            check(list(im.size) == rec["pixels"] and min(im.size) > 600 and rec["caption"], p)
            im.verify()
    # Re-rank directly from case scores, independently of the plotting code.
    values = {
        (r["case"], int(r["training_seed"]), r["arm"]): float(r["q"])
        for r in read_rows(folder / "per-case.csv.gz")
        if r["reference"] == "mean"
    }
    samples = sorted({k[0] for k in values})
    panels = list(read_rows(folder / "crops.csv"))
    check(len(panels) == (6 if split == TEST and len(methods) == 4 else 3), "Crop support")
    for r in panels:
        a, b = r["candidate"], r["baseline"]
        delta = {case: [values[case, s, a] - values[case, s, b] for s in SEEDS] for case in samples}
        ordered = sorted((fmean(d), case) for case, d in delta.items())
        idx = {"Best": 0, "Lower median": len(samples) // 2 - 1, "Worst": len(samples) - 1}[
            r["role"]
        ]
        value, case = ordered[idx]
        seed = min(range(3), key=lambda i: (abs(delta[case][i] - value), i))
        check(
            r["case"] == case
            and int(r["rank"]) == idx + 1
            and int(r["training_seed"]) == SEEDS[seed]
            and abs(float(r["case_delta"]) - value) < 1e-12
            and abs(float(r["fit_delta"]) - delta[case][seed]) < 1e-12
            and int(r["box"]) == 64
            and all(
                0 <= int(r[k + "0"]) <= 192 and int(r[k + "0"]) <= int(r[k]) < int(r[k + "0"]) + 64
                for k in "xy"
            ),
            "Crop selection",
        )
    return dict(figures=count, crops=len(panels), case_ranks_verified=True)


def development(folder, files):
    """Verify development decisions and replay their assigned comparisons."""
    selection = read_json(folder / "selection.json")
    replay = independent(read_rows(folder / "per-case.csv.gz"), selection)
    check(
        replay == read_json(folder / "analysis.json")["independent_selection"], "Development replay"
    )
    for name, count in [
        ("grid.csv", 40),
        ("boundary.csv", 84),
        ("folds.csv", 60),
        ("seed-omissions.csv", 18),
        ("choice-frequencies.csv", 48),
        ("out-of-fold.csv.gz", 6480),
        ("fold-effects.csv", 600),
    ]:
        check(sum(1 for _ in read_rows(folder / name)) == count, name)
    grid = {r["arm"]: r for r in read_rows(folder / "grid.csv")}
    old = read_json(folder / "archive-block.json")["rebuilt"]
    for arm, r in old.items():
        check(
            all(abs(float(grid[arm][k]) - v) <= 1e-12 for k, v in r.items()),
            "Historical reproduction",
        )
    for g in selection["grids"].values():
        for k, d in g["full"]["decisions"].items():
            for rho, q in d["objectives"].items():
                check(abs(float(grid[k + "@" + rho]["q"]) - q) < 1e-12, "Plotted q or selection")
    check(
        sha256(folder / "selection.json") == files[(folder / "selection.json").as_posix()],
        "Selection hash",
    )
    return replay


def transfer_checks(folder, coverage):
    """Match each transfer row to its split-specific source estimates."""
    from .lock import gate

    gate()
    spec = read_json(LOCK)["spec"]["test"]
    receipts = read_json(folder / "sources.json")
    check(
        receipts["lock"] == sha256(LOCK) and receipts["access"] == sha256(ACCESS), "Test provenance"
    )
    policy = receipts["cache"]
    expected = spec["expected"]
    check(
        coverage["predictions"] == expected["predictions"]
        and coverage["scores"] == expected["scores"]
        and coverage["new"] == policy["new"]
        and coverage["reused"] == policy["reused"]
        and coverage["new_steps"] == policy["logical_steps"]
        and coverage["new_calls"] == policy["new_calls"],
        "Frozen test coverage",
    )
    roles = list(read_rows(folder / "roles.csv"))
    check(
        [(r["role"], r["arm"]) for r in roles]
        == list(zip(CFG["test_roles"], [spec["roles"][k] for k in CFG["test_roles"]], strict=True)),
        "Role map",
    )
    check(set(coverage["by_method"]) == set(spec["settings"]), "Unlisted test arm")
    tables = {}
    for split in (DEV, TEST):
        index = {r["name"]: r["contrast"] for r in read_rows(OUT / split / "contrast-index.csv")}
        rows = {
            (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
            for r in read_rows(OUT / split / "effects.csv")
        }
        tables[split] = index, rows
    seen = set()
    for r in read_rows(OUT / "transfer.csv"):
        key = r["contrast"], r["reference"], r["spp"], r["training_seed"]
        check(key not in seen and key[0] in CFG["comparisons"][TEST], "Transfer duplication")
        seen.add(key)
        for split, prefix in [(DEV, "dev_"), (TEST, "test_")]:
            idx, rows = tables[split]
            src = rows[idx[key[0]], *key[1:]]
            check(
                all(src[k[len(prefix) :]] == v for k, v in r.items() if k.startswith(prefix)),
                "Transfer row does not match split",
            )
        for field in ("q", "e"):
            flipped = np.sign(float(r["dev_" + field + "_delta"])) != np.sign(
                float(r["test_" + field + "_delta"])
            )
            check(str(flipped) == r[field + "_sign_change"], "Sign change")
    check(len(seen) == (3 if len(spec["settings"]) == 3 else 6) * 36, "Transfer matrix")
    return dict(
        lock=sha256(LOCK), first_access=sha256(ACCESS), unique_transfer_rows=len(seen), cache=policy
    )


def validate(split):
    """Check split coverage, solver traces, numerical replay and figure records."""
    check(split in (DEV, TEST), split)
    run = checked_run()
    if split == TEST:
        from .lock import gate

        gate()
    folder = OUT / split
    tests = read_json(OUT / "tests.json")
    check(
        tests["passed"] == len(tests["tests"]) > 0 and tests["failed"] == tests["skipped"] == 0,
        "Tests",
    )
    verify_files(tests["files"])
    coverage = read_json(folder / "coverage.json")
    proof = read_json(folder / "rescore.json")["verified"]
    analysis = read_json(folder / "analysis.json")
    replay = read_json(folder / "replay.json")
    verify(folder / "analysis.json", replay["analysis"])
    verify(folder / "coverage.json", analysis["coverage"])
    verify(source_file("e13_replay.py"), replay["source"])
    verify(source_file("e13_verify.py"), proof["source"])
    verify_files(analysis["source"])
    verify_files(analysis["files"])
    verify_files(coverage["files"])
    expected = CFG["expected"][split]
    pairs = expected["pairs"]
    methods = SETTINGS if split == DEV else read_json(LOCK)["spec"]["test"]["settings"]
    check(
        coverage["parents"] == expected["parents"]
        and coverage["observations"] == expected["cases"]
        and coverage["predictions"] == len(methods) * pairs
        and coverage["scores"]
        == 3 * coverage["predictions"]
        == coverage["unique_scores"]
        == proof["scores"]
        == replay["case_scores"]
        and not coverage["missing"]
        and not coverage["duplicate_keys"]
        and coverage["by_method"] == {k: pairs for k in methods}
        and coverage["new"] + coverage["reused"] == coverage["predictions"]
        and coverage["all_trace_rows"] == pairs * (1 + 8 * (len(methods) - 1)),
        "Coverage",
    )
    check(
        replay["paired"] == analysis["total_pairs"] == analysis["contrasts"] * pairs * 3
        and replay["contrasts_by_reference"] == analysis["contrasts"] * 3
        and max(replay["max_discrepancy"].values()) <= 1e-9
        and analysis["seed"] == 74013
        and replay["draws"] == analysis["draws"] == 10000,
        "Effect verification",
    )
    steps = Counter()
    for r in read_rows(folder / "traces.csv.gz"):
        steps[r["cached"]] += 1
    check(
        steps["False"] == coverage["new_calls"]
        and sum(steps.values()) == coverage["all_trace_rows"],
        "Calls",
    )
    block_order = ["archive"] + ORDER if split == DEV else ["fixed"]
    block_times = [read_json(folder / (b + "-block.json")) for b in block_order]
    # The timestamps provide an independent check that
    # measurements followed the prescribed block order.
    check([r["utc"] for r in block_times] == sorted(r["utc"] for r in block_times), "Out of order")
    files = hashes(
        [p for p in folder.rglob("*") if p.is_file() and p.name != "verification.json"]
        + [OUT / "tests.json"]
    )
    code = {
        **tests["files"],
        **hashes(
            [
                source_file(n + ".py")
                for n in (
                    "e13_design",
                    "e13_dev",
                    "e13_cpu",
                    "e13_select",
                    "e13_roles",
                    "e13_contrasts",
                    "e13_verify",
                    "e13_lock",
                    "e13_stats",
                    "e13_replay",
                    "e13_figures",
                    "e13_validate",
                    "e13_transfer",
                    "e12_transfer",
                    "e10_data",
                    "e12_stats",
                    "e12_verify",
                    "e09_tables",
                )
            ]
        ),
    }
    if split == DEV:
        check(
            all(
                coverage[k] == expected[k]
                for k in ("predictions", "scores", "new", "new_scores", "new_steps", "reused")
            )
            and analysis["labels"] == 121,
            "Development matrix",
        )
        choice = development(folder, files)
        transfer = None
    else:
        files.update(hashes([OUT / "transfer.csv"]))
        choice = None
        transfer = transfer_checks(folder, coverage)
    parity = read_json(folder / "parity.json")
    result = dict(
        complete=True,
        split=split,
        id=ID,
        code=code,
        files=files,
        independent_selection=choice,
        transfer=transfer,
        predictions=coverage["predictions"],
        scores=coverage["scores"],
        missing=[],
        duplicates=0,
        unique_contrasts=analysis["contrasts"],
        labels=analysis["labels"],
        pairs_per_reference=pairs,
        replay_max=max(replay["max_discrepancy"].values()),
        step_checks=dict(steps),
        exact_parity=parity["exact"],
        verification_only_calls=parity["total_calls"],
        independent_score_max=max(
            max(r["independent_max"].values()) for r in proof["checks"].values()
        ),
        verification_only_s=parity["elapsed_s"],
        blocks_s={r["block"]: r["elapsed_s"] for r in block_times},
        tests=tests["passed"],
        illustrations=illustration_checks(folder, split, methods),
    )
    path = folder / "verification.json"
    if not path.exists():
        immutable(path, dict(utc=now(), command=sys.orig_argv, **result))
    saved = read_json(path)
    check(
        saved == dict(utc=saved["utc"], command=saved["command"], **result), "Verification changed"
    )
    print(
        split,
        "verified",
        result["predictions"],
        result["scores"],
        result["unique_contrasts"],
        choice,
        flush=True,
    )


if __name__ == "__main__":
    guarded(lambda: validate(sys.argv[1]))
