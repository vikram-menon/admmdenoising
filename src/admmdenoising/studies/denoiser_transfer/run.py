"""E06 resumable stages. No audit case can run without the final development lock."""

import argparse
import multiprocessing as mp
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from admmdenoising.paths import source_file

from .adapters import backend
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    LOCAL,
    PREV,
    REPORT,
    cases,
    check_run,
    grid,
    immutable,
    now,
    read_json,
    require,
    save_csv,
    sha256,
    single,
    verify_lock,
    write_json,
)
from .registry import extend, rank, select
from .store import process, read_case


def source():
    """Identify the local source files used to reproduce a stage."""
    folder = Path(__file__).parent
    return {
        p.name: sha256(p)
        for p in [
            Path(__file__),
            *(
                folder / f"{k}.py"
                for k in ("adapters", "plan", "bm3d", "engine", "registry", "store")
            ),
        ]
    }


def compute(state, args):
    """Execute one planned observation and return its key and receipt digest."""
    model, stage, methods, e, h = args
    try:
        return e["case"], process(state, model, stage, methods, e, h)
    except Exception:
        path = ART / "failures" / model / stage / e["case"]
        write_json(
            path / "failure.json", dict(utc=now(), case=e, traceback=traceback.format_exc(), plan=h)
        )
        raise


def bm_case(args):
    """Run one BM3D job with worker-local backend state."""
    with backend("bm3d") as (state, _):
        return compute(state, args)


def run_stage(m, stage, methods, state, workers=1):
    """Resume a stage by validating its plan and collecting per-case receipts."""
    folder = REPORT / "stages"
    label = f"{m}-{stage}"
    reporting = folder / (label + ".json")
    split = AUDIT if stage == "locked" else DEV
    lock = None
    if split == AUDIT:
        verify_lock()
        lock = sha256(REPORT / "lock.json")
    entries = cases(split)
    plan = folder / (label + "-plan.json")
    h = immutable(
        plan,
        dict(
            source=source(),
            methods=methods,
            model=m,
            stage=stage,
            split=split,
            keys=[e["case"] for e in entries],
            workers=workers,
            expected=len(entries) * len(methods),
            lock=lock,
            run=sha256(REPORT / "run.json"),
            registry=sha256(REPORT / "plan.json"),
        ),
    )
    args = [(m, stage, methods, e, h) for e in entries]
    records = {}
    print(now(), label, "start", len(args), len(methods), "workers", workers, flush=True)

    def receive(results):
        """Associate each completed worker result with its observation."""
        for case, digest in results:
            records[case] = digest
            if len(records) % 5 == 0 or len(records) == 1:
                print(now(), label, len(records), flush=True)

    if m == "bm3d" and workers > 1:
        # The native 3.0.9 library retains its return buffers until process exit.
        # Bound live memory by recycling a child after each grid observation.
        lifetime = {"direct": 10, "grid": 1, "boundary": 4, "matched": 2, "locked": 1}[stage]
        existing = [
            job for job in args if (ART / m / stage / job[3]["case"] / "receipt.json").exists()
        ]
        rest = [job for job in args if job not in existing]
        receive(map(lambda a: compute(state, a), existing))
        if rest:
            with mp.get_context("spawn").Pool(workers, maxtasksperchild=lifetime) as pool:
                receive(pool.imap_unordered(bm_case, rest, chunksize=1))
    else:
        receive(compute(state, a) for a in args)
    assert len(records) == len(entries)
    immutable(reporting, dict(plan=h, keys=[x["method"] for x in methods], records=records))
    if split == AUDIT or stage == "matched":
        return []
    return summarize(m, stage)


def summarize(m, stage):
    """Require full development coverage before ranking a stage's settings."""
    root = REPORT / "stages"
    log = read_json(root / f"{m}-{stage}.json")
    plan = root / f"{m}-{stage}-plan.json"
    require(plan, log["plan"])
    groups = defaultdict(list)
    for e in cases(DEV):
        folder = ART / m / stage / e["case"]
        require(folder / "receipt.json", log["records"][e["case"]])
        rec = read_case(folder, dict(entry=e, schedule_sha256=log["plan"]), verify=False)
        for row in rec["results"]:
            groups[row["method"]].append((e, row))
    summary = []
    for job in read_json(plan)["methods"]:
        pairs = groups[job["method"]]
        assert len(pairs) == len({e["case"] for e, r in pairs}) == 60
        by = defaultdict(lambda: defaultdict(list))
        for e, r in pairs:
            assert r["status"] == "ok"
            by[e["parent"]][e["spp"]].append(r["scores"]["mean"]["q"])
        # Require both budgets and all three repeats per scene. A row count alone cannot detect a
        # missing repeat replaced by another scene's result.
        assert len(by) == 10 and all(
            sorted(v) == [8, 32] and all(len(a) == 3 for a in v.values()) for v in by.values()
        )
        ok = all(v is not None for family in by.values() for vals in family.values() for v in vals)
        q = (
            fmean(fmean(fmean(vals) for vals in family.values()) for family in by.values())
            if ok
            else None
        )
        summary.append(
            dict(
                **job,
                stage=stage,
                eligible=ok,
                observations=len(pairs),
                parents=len(by),
                q=q,
                rgb_rmse=fmean(r["scores"]["mean"]["rgb_rmse"] for _, r in pairs),
                total_s=fmean(r["total_s"] for _, r in pairs),
            )
        )
    save_csv(root / f"{m}-{stage}.csv", summary)
    return summary


def development(m, state, n):
    """Calibrate direct noise levels before searching and extending the penalty grid."""
    direct = run_stage(m, "direct", [single(m, s) for s in CFG["sigma_255"][m]], state, n)
    pick = rank(direct)
    immutable(REPORT / "stages" / (m + "-sigma.json"), pick)
    s = pick["sigma_255"]
    print(m, "direct strength", s, flush=True)
    base = run_stage(m, "grid", grid(m, s, CFG["rho"]), state, n)
    request = extend(base)
    immutable(REPORT / "stages" / (m + "-extend.json"), request)
    extra = []
    if request:
        extra = run_stage(m, "boundary", grid(m, s, [float(x) for x in request]), state, n)
    selected = select(direct + base + extra)
    immutable(REPORT / "stages" / (m + "-selection.json"), selected)
    print(
        now(),
        m,
        "selected",
        [(k, v["scalar"]["rho"]) for k, v in selected["per_k"].items()],
        flush=True,
    )


def main():
    """Run the requested model stage after checking inherited files and audit eligibility."""
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "matched", "locked"])
    p.add_argument("models", nargs="+", choices=[*LOCAL, "none"])
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    check_run()
    plan = read_json(REPORT / "plan.json")
    require(REPORT / "run.json", plan["run"])
    require(REPORT / "adapter-tests.json", plan["adapters"])
    for key, h in read_json(PREV / "transfer-environment.json")["source"].items():
        require(Path(key), h)
    for m in a.models:
        n = a.workers if m == "bm3d" else 1
        if m in LOCAL:
            pilot = read_json(REPORT / "pilot" / (m + "-plan.json"))
            for name, h in pilot["code"].items():
                require(source_file(name), h)
        with backend(m) as (state, setup):
            print(m, "setup", setup, flush=True)
            if a.stage == "dev":
                development(m, state, n)
            else:
                if a.stage == "locked":
                    verify_lock()
                registry = read_json(REPORT / "method-registry.json")
                jobs = [job for job in registry["methods"] if job["model"] == m]
                assert jobs
                run_stage(m, a.stage, jobs, state, n)


if __name__ == "__main__":
    main()
