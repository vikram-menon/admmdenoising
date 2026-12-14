"""Fixed protocol and selection functions for dev-only E09 supplementary inference."""

import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .data import ART, REPORT, check, now, read_json, sha256, verify

CONFIG = Path("configs/protocols/training_penalty_sweep.json")
PLAN = read_json(CONFIG)
ID = PLAN["id"]
OUT, WORK = REPORT.parent / ID, ART.parent / ID
START = datetime.fromisoformat(PLAN["start"]).timestamp()
END = min(
    START + PLAN["max_seconds"], datetime.fromisoformat(PLAN["original_deadline"]).timestamp()
)
SEEDS = PLAN["seeds"]
REFS = PLAN["references"]
CENTERS = PLAN["centers_in_priority_order"]
SOLVERS = PLAN["solvers"]
TIE = PLAN["tie"]


def clock():
    """Report wall-clock and storage headroom for the supplementary work."""
    return dict(
        utc=now(),
        elapsed_s=time.time() - START,
        remaining_s=END - time.time(),
        before_reserve_s=END - time.time() - PLAN["reserve_seconds"],
        free_bytes=shutil.disk_usage(".").free,
    )


def budget():
    """Check that sufficient resources remain for the next stage."""
    b = clock()
    check(b["before_reserve_s"] > 0 and b["free_bytes"] > 3e9, b)
    return b


def original(name):
    """Verify an original E09 results file against its recorded digest."""
    p = REPORT / name
    ledger = REPORT / "closeout.json"
    verify(ledger, PLAN["original_closeout"])
    verify(p, read_json(ledger)["hashes"][p.as_posix()])
    return p


def choose(q, cost, centers, train, seeds):
    """Arrays have axes center, paired seed, parent. Slice *before* any reduction."""
    check(len(train) and len(seeds), "Empty training subset")

    def restrict(x):
        """Average the chosen fits and scenes only after excluding the held-out indices."""
        # Slice one axis at a time to select every seed and scene
        # combination without pairing their indices.
        rows = x[:, seeds, :][:, :, train]
        check(np.isfinite(rows).all(), "Incomplete selection set")
        return rows.mean(1).mean(1)

    values, times = restrict(q), restrict(cost)
    candidates = np.flatnonzero(values <= values.min() + TIE)
    j = min(candidates, key=lambda i: (times[i], str(centers[i])))
    return centers[j]


def folds(parents):
    """Yield each scene together with all other scenes available for fitting."""
    for p in parents:
        yield p, [i for i in parents if i != p]


def joint(weighted, scalar, single):
    """Classify whether the weighted solver beats scalar, one call, both or neither."""
    a, b = weighted - scalar, weighted - single
    if abs(a) <= TIE or abs(b) <= TIE:
        return "tie"
    return ("both" if b < 0 else "scalar_only") if a < 0 else ("once_only" if b < 0 else "neither")
