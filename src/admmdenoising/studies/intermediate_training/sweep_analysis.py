"""Analyze complete dev-v2 blocks without loading predictions or refitting networks."""

import csv
import gzip
import io
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from admmdenoising.paths import source_file

from .data import check, immutable, read_json, read_rows, sha256, verify
from .sweep_design import CENTERS, OUT, PLAN, WORK, clock, original
from .sweep_grid import Grid, selection_summary
from .sweep_stats import (
    NAMES,
    ORDER,
    artifact_rows,
    compare,
    joint_cases,
    joint_summary,
    method_effects,
    omissions,
    paired,
    ranges,
    reference_checks,
    seed_consistency,
    seed_effects,
    sensitivity,
    subgroups,
    summarize,
    tradeoffs,
)


class Tables:
    """Build each table by streaming complete contrasts. Publish deterministic output on success."""

    def __init__(self, dest):
        """Track open streams, row counts and digests by table name."""
        self.dest = dest
        self.stack = ExitStack()
        self.writers = {}
        self.files = {}
        self.rows = Counter()

    def __enter__(self):
        """Prepare the destination before opening any output streams."""
        self.dest.mkdir(parents=True, exist_ok=True)
        return self

    def add(self, label, records):
        """Open a table on its first row and append records in that column order."""
        for row in records:
            if label not in self.writers:
                f = self.stack.enter_context((self.dest / (label + ".tmp")).open("wb"))
                if label.endswith(".gz"):
                    f = self.stack.enter_context(
                        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=5)
                    )
                stream = self.stack.enter_context(io.TextIOWrapper(f, encoding="utf-8", newline=""))
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
                self.writers[label] = writer
            writer = self.writers[label]
            check(row.keys() == set(writer.fieldnames), label)
            writer.writerow(row)
            self.rows[label] += 1

    def __exit__(self, exc, val, tb):
        """Close all streams and publish completed tables only on success."""
        self.stack.close()
        if exc:
            return False
        for label in self.writers:
            p, tmp = self.dest / label, self.dest / (label + ".tmp")
            h = sha256(tmp)
            if p.exists():
                verify(p, h)
                tmp.unlink()
            else:
                tmp.replace(p)
            self.files[label] = h


def full_held(rows):
    """Compare full-data and leave-one-scene-out estimates and flag reversals."""
    by_name = {r["contrast"]: r for r in rows}
    for k, r in by_name.items():
        if not k.startswith("held-"):
            continue
        f = by_name[k[5:]]
        record = dict(contrast=k, full=f["contrast"])
        for name in NAMES:
            record.update(
                {
                    name + "_full": f[name],
                    name + "_held": r[name],
                    name + "_gap": r[name] - f[name],
                    name + "_reversed": compare(r[name], f[name]),
                }
            )
        yield record


def gate(grid, choices, dest):
    """Authorize only the prespecified placement test after the mandatory work is available."""
    check(grid.centers == sorted(CENTERS) and not grid.shuffle, "Complete sweep required")
    data = read_json(dest / "summary.json")
    for name, h in data["files"].items():
        verify(dest / name, h)
    blocks = [read_json(OUT / (str(c) + "-block.json")) for c in CENTERS]
    wall = [b["block_wall_s"] for b in blocks]
    # Five shuffles per pair vs six main images. Round up to six and allow 35% drift.
    projected = max(wall) * 0.5 * 1.35
    verify_s = max(read_json(OUT / str(c) / "checks.json")["elapsed"] for c in CENTERS) * 0.5 + 120
    analysis_s = max(45.0, data["elapsed"] * 0.10)
    b = clock()
    ok = bool(
        b["before_reserve_s"] > projected + verify_s + analysis_s + 300 and b["free_bytes"] > 5e9
    )
    decision = dict(
        allow=ok,
        rho=choices["MS", "S", -1],
        plan=sha256(OUT / "inference.json"),
        block_times=wall,
        projected_s=projected,
        extra_score_checks_s=verify_s,
        analysis_allowance_s=analysis_s,
        additional_buffer_s=300,
        reserve_s=PLAN["reserve_seconds"],
        analysis=sha256(dest / "summary.json"),
        **b,
    )
    immutable(OUT / "shuffle-decision.json", decision)
    print(decision, flush=True)


def analyze(grid, dest, subset=None):
    """Stream the requested contrasts and record coverage and computation costs."""
    cpu, start = time.process_time(), time.perf_counter()
    choices, fits = grid.fit()
    refits, other = {}, []
    for _, label, seeds, parents in omissions(grid):
        refits[label], rows = grid.fit(label, seeds, parents)
        other.extend(rows)
    roster = [c for c in grid.roster if subset is None or c.policy in subset]
    primary, joints, loo = [], [], []
    with Tables(dest) as t:
        if grid.centers:
            t.add("selection.csv", selection_summary(grid, choices))
            t.add("selection-folds.csv.gz", fits)
            t.add("selection-diagnostics.csv.gz", other)
        t.add("method-means.csv.gz", summarize(grid))
        parents = list(range(10))
        for i, c in enumerate(roster):
            assignment = grid.schedule(c, choices, parents)
            x = grid.resolve(assignment, parents)
            t.add(
                "assignments.csv.gz",
                (
                    dict(
                        **c.info,
                        parent=p,
                        **{
                            k: assignment[j][ix] if j < len(assignment) else None
                            for j, k in enumerate(ORDER)
                        },
                    )
                    for ix, p in enumerate(grid.parents)
                ),
            )
            t.add("paired.csv.gz", paired(grid, c, x))
            effects = list(method_effects(grid, c, x))
            primary.append(effects[0])
            t.add("effects-by-spp-reference.csv.gz", effects)
            t.add("seed-effects.csv.gz", seed_effects(c, x))
            t.add("seed-consistency.csv.gz", seed_consistency(c, x))
            t.add("reference-sensitivity.csv.gz", reference_checks(c, x))
            t.add("artifact-effects.csv.gz", artifact_rows(c, x))
            t.add("tradeoffs.csv.gz", tradeoffs(grid, c, x))
            t.add("parents-families.csv.gz", subgroups(grid, c, x))
            joints.extend(joint_cases(grid, c, x, assignment))
            loo.extend(sensitivity(grid, c, x, choices, refits))
            if i % 25 == 0:
                print(i, len(roster), c.name, round(time.perf_counter() - start, 2), flush=True)
        t.add("effects.csv", primary)
        t.add("interactions.csv", (r for r in primary if r["kind"].endswith("-interaction")))
        t.add("full-vs-held.csv", full_held(primary))
        t.add("omissions.csv.gz", loo)
        t.add("ranges.csv.gz", ranges(loo))
        t.add("joint-parents.csv", joints)
        t.add("joint.csv", joint_summary(joints))
    check(
        t.rows["paired.csv.gz"] == 540 * len(roster)
        and t.rows["assignments.csv.gz"] == 10 * len(roster)
        and t.rows["effects.csv"] == len(roster),
        "Incomplete contrast matrix",
    )
    stats = dict(
        centers=grid.centers,
        shuffle=grid.shuffle,
        contrasts=len(roster),
        interactions=sum(c.interaction for c in roster),
        files=t.files,
        rows=dict(t.rows),
        elapsed=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        **clock(),
    )
    if not (dest / "summary.json").exists():
        immutable(dest / "summary.json", stats)
    else:
        check(t.files == read_json(dest / "summary.json")["files"], dest)
    print(len(roster), round(stats["elapsed"], 2), stats["rows"], flush=True)
    return choices


def main(mode):
    """Check available blocks and run the corresponding analysis plan."""
    start = time.perf_counter()
    check(mode in ("history", "sweep", "placement", "gate", "preview"), mode)
    shuffle = mode == "placement"
    centers = (
        [c for c in CENTERS if (OUT / str(c) / "checks.json").exists()] if mode != "history" else []
    )
    if mode == "sweep":
        check(centers == CENTERS[: len(centers)] and centers, "Complete center blocks")
    if shuffle:
        check(centers == CENTERS, "Shuffle requires full grid")
    dest = OUT / ("placement" if shuffle else "analysis")
    if mode in ("history", "preview"):
        dest = WORK / (mode + "-" + str(time.time_ns()))
    policy = dict(
        centers=centers,
        shuffle=shuffle,
        controls=sha256(OUT / "controls.csv.gz"),
        original=sha256(original("artifact-metrics.csv.gz")),
        plan=sha256(OUT / "inference.json"),
        files={
            s: sha256(source_file(s + ".py"))
            for s in (
                "e09s_design",
                "e09s_grid",
                "e09s_stats",
                "e09s_analysis",
                "e09_stats",
                "e09s_export",
            )
        },
        inputs={
            k: sha256(OUT / k / "checks.json")
            for k in [*map(str, centers), *(["shuffle"] if shuffle else [])]
        },
    )
    if not (dest / "plan.json").exists():
        immutable(dest / "plan.json", dict(command=sys.orig_argv, policy=policy, **clock()))
    # A resumed analysis must use the same centers and selection rules as its earlier exports.
    check(read_json(dest / "plan.json")["policy"] == policy, "Analysis inputs changed")
    grid = Grid(centers, shuffle)
    if mode == "gate":
        gate(grid, grid.fit()[0], dest)
        return
    print(dest, time.perf_counter() - start, flush=True)
    analyze(grid, dest, {"shuffle"} if shuffle else None)


if __name__ == "__main__":
    main(sys.argv[1])
