"""Local, resumable E08 scoring of the fixed 33 archived outputs per observation."""

import argparse
import os
import shutil
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
import psutil

from admmdenoising.paths import archive_run_id
from admmdenoising.studies.pooled_variance.data import canonical
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import digest

from .archive import (
    ART,
    CFG,
    ID,
    REFS,
    REPORT,
    ROOT5,
    ROOT6,
    RUN,
    V5,
    V6,
    check,
    environment,
    guard,
    immutable,
    ledger,
    load,
    plan,
    read_json,
    read_plan,
    sha256,
    utc,
    verify,
    write_json,
)
from .metrics import DisplayReference, Reference

HISTORICAL = (
    "rgb_rmse",
    "raw_rgb_rmse",
    "q",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_bias",
    "dim_n",
    "highlight_n",
    "lost_highlights",
)
THREADS = ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


@lru_cache(None)
def receipts(model):
    """Find the receipt set for a reused E05 prediction or locked E06 model."""
    if model == "E05":
        data = read_json(V5 / "audit-receipts.json")
        return data["plan_sha256"], data["records"]
    data = read_json(V6 / "stages" / f"{model}-locked.json")
    return data["plan"], data["records"]


def read_archive(entry, targets, model, methods):
    """Check the whole container, then read only the requested array keys."""
    guard(entry)
    case = entry["case"]
    schedule, records = receipts(model)
    previous = model == "E05"
    directory = (ROOT5 if previous else ROOT6 / model / "locked") / case
    receipt = verify(directory / "receipt.json", records[case])
    record = verify(directory / "record.json", read_json(directory / "receipt.json")["sha256"])
    rec = read_json(directory / "record.json")
    meta = dict(entry=entry, schedule_sha256=schedule)
    if previous:
        meta.update(
            entry=dict(entry, run=archive_run_id(V5)), env=sha256(V5 / "transfer-environment.json")
        )
    check(meta == rec["metadata"] and targets == rec["target_sha256"], directory)
    path = directory / "arrays.npz"
    archive = verify(path, rec["arrays_sha256"])
    check(path.stat().st_size == rec["bytes"], path)
    rows = {r["method"]: r for r in rec["results"]}
    check(len(rows) == len(rec["results"]), path)
    found = {}
    with np.load(path, allow_pickle=False) as z:
        check(
            len(z.files) == len(set(z.files))
            and set(z.files) == {r["array"] for r in rows.values()},
            path,
        )
        for m in methods:
            if previous and m["method"] not in rows:
                continue
            r = rows[m["method"]]
            check(
                all(
                    r[k] == m[k]
                    for k in (
                        "solver",
                        "model",
                        "alpha",
                        "rho",
                        "step",
                        "sigma_255",
                        "conditioning",
                        "permutation",
                        "trajectory_id",
                    )
                ),
                path,
            )
            a = z[r["array"]]
            check(a.shape == (256, 256, 3) and a.dtype == np.float32 and np.isfinite(a).all(), path)
            h = digest(a)
            check(
                h == r["prediction_sha256"] and h[:24] == r["array"] and r["status"] == "ok", path
            )
            check(len(rec["traces"].get(r["trajectory_id"], [])) >= m["step"], m["method"])
            found[m["arm"]] = (r, a)
    return found, dict(
        path=path.as_posix(),
        bytes=rec["bytes"],
        archive=archive,
        receipt=receipt,
        record=record,
        selected=len(found),
    )


def predictions(entry, methods, bundle, targets, maps, index):
    """Resolve aliases and check the provenance of each image before scoring."""
    case = entry["case"]
    raw = digest(bundle["beauty"])
    stamp = {k: digest(t) for k, t in targets.items()}
    groups = defaultdict(list)
    for m in methods:
        groups[m["model"]].append(m)
    prev, prior = read_archive(entry, stamp, "E05", methods)
    records, images, provenance = {"E05": prior}, {}, {}
    for model, group in groups.items():
        found, records[model] = read_archive(entry, stamp, model, group)
        for m in group:
            arm = m["arm"]
            row, a = found[arm]
            check(row["input_digest"] == raw, arm)
            c = (
                maps.conditioning("spatial", m["sigma_255"])[0]
                if m["conditioning"] == "spatial"
                else None
            )
            # Rebuild the solver penalty (W) and check it separately from the denoiser's noise
            # input (C). Equal conditioning alone does not identify a trajectory.
            w = maps.weight(m["solver"], m["rho"], m["alpha"]) if m["rho"] is not None else None
            check(row["c_sha256"] == (digest(c) if c is not None else None), (case, arm, "C"))
            check(row["w_sha256"] == (digest(w) if w is not None else None), (case, arm, "W"))
            for ref in REFS:
                stored = index[case, arm, ref]
                check(
                    all(
                        (row[k] or "") == stored[k]
                        for k in (
                            "array",
                            "input_digest",
                            "prediction_sha256",
                            "w_sha256",
                            "c_sha256",
                        )
                    ),
                    (case, arm),
                )
                check(
                    all(float(stored[k]) == row["scores"][ref][k] for k in HISTORICAL),
                    (case, arm, ref),
                )
            if row.get("source_run") == archive_run_id(V5):
                check(arm in prev and row["source_receipt"] == prior["receipt"], arm)
            if arm in prev:
                old, b = prev[arm]
                check(
                    old["input_digest"] == raw and np.array_equal(a, b), (case, arm, "E05 parity")
                )
                a = b
            if arm == "raw":
                check(np.array_equal(a, bundle["beauty"]), "Raw mismatch")
            images[arm] = a
            provenance[arm] = dict(
                e05_exact=arm in prev,
                from_archive="E05" if arm in prev else "E06",
                output_min=float(a.min()),
                output_max=float(a.max()),
                output_negative=int((a.min(-1) < 0).sum()),
                output_over_4=int((a.max(-1) > 4).sum()),
                output_over_next_float=int(
                    (a.max(-1) > np.nextafter(np.float32(4), np.float32(5))).sum()
                ),
            )
    return images, provenance, records


def score_case(e, run, index):
    """Score all archived arms against the same references and record stage runtimes."""
    t0 = perf_counter()
    bundle, targets = load(e, run["scenes"])
    maps = Maps(bundle)
    images, provenance, records = predictions(e, run["methods"], bundle, targets, maps, index)
    t1 = perf_counter()
    check(list(targets) == list(REFS), "Reference order")
    data, correlations = [], []
    parity = {k: 0.0 for k in HISTORICAL}
    for ref, target in targets.items():
        ev = Reference(images["raw"], target)
        view = DisplayReference(target)
        for arm, a in images.items():
            tr, regions = ev.score(a)
            check(tr["pixels"] == 65536, "Raster")
            stored = index[e["case"], arm, ref]
            for key in HISTORICAL:
                diff = abs(regions[key] - float(stored[key]))
                check(diff < 1e-12, (e["case"], arm, ref, key, diff))
                parity[key] = max(parity[key], diff)
            check(provenance[arm]["output_over_4"] == int(stored["output_over_n"]), arm)
            data.append(
                dict(arm=arm, reference=ref, transitions=tr, regions=regions, display=view.score(a))
            )
        for name, values in (("firefly", maps.fire), ("pooled", maps.pooled)):
            correlations.append(
                dict(reference=ref, map=name, score_sha256=digest(values), **ev.correlation(values))
            )
    result = dict(
        case=e["case"],
        provenance=provenance,
        archives=records,
        max_error=parity,
        rows=data,
        correlations=correlations,
    )
    return result, dict(read_map_verify_s=t1 - t0, score_s=perf_counter() - t1)


def checked_case(entry, plan_hash):
    """Require a matching plan and intact result before skipping an existing case."""
    guard(entry)
    path = ART / entry["case"]
    receipt = read_json(path / "receipt.json")
    check(receipt["plan"] == plan_hash and receipt["case"] == entry["case"], path)
    verify(path / "scores.json", receipt["sha256"])
    result = read_json(path / "scores.json")
    check(
        result["case"] == entry["case"]
        and len(result["rows"]) == 99
        and len(result["correlations"]) == 6,
        path,
    )
    return result, receipt


def save_case(entry, result, times, plan_hash):
    """Write case outputs before the receipt that marks them complete."""
    folder = ART / entry["case"]
    h = immutable(folder / "scores.json", result)
    receipt = dict(case=entry["case"], plan=plan_hash, sha256=h, utc=utc().isoformat(), **times)
    immutable(folder / "receipt.json", receipt)
    check(checked_case(entry, plan_hash)[0] == result, folder)


def clock_info(run):
    """Report elapsed and remaining time, available disk space and peak memory."""
    elapsed = (utc() - datetime.fromisoformat(run["start_utc"])).total_seconds()
    return dict(
        utc=utc().isoformat(),
        elapsed_s=elapsed,
        remaining_s=run["limit_seconds"] - elapsed,
        disk_free=shutil.disk_usage(".").free,
        peak_bytes=psutil.Process().memory_info().peak_wset,
    )


def budget(run, estimate=0):
    """Reserve time for final checks before starting another batch."""
    now = clock_info(run)
    check(now["disk_free"] > 1024**3, "Free space below 1 GiB")
    check(now["remaining_s"] > run["closeout_reserve"] + estimate, "Stop scaling for closeout")
    return now


def launch(mode):
    """Resume verified cases and run the pilot or full audit within the resource budget."""
    cv2.setNumThreads(1)
    run = read_plan()
    budget(run)
    check(
        environment() == run["versions"]
        and all(run["threads"][k] == os.environ.get(k) == "1" for k in THREADS),
        "Environment mismatch",
    )
    index = ledger(run["cases"], run["methods"])
    h = sha256(RUN)
    smoke = [e for e in run["cases"] if e["parent"] == CFG["smoke_parent"] and e["repeat"] == 1]
    check([e["spp"] for e in smoke] == [8, 32], "Pilot coverage")
    pilot = REPORT / "pilot.json"
    if mode == "pilot":
        times = []
        for entry in smoke:
            budget(run)
            result, t = score_case(entry, run, index)
            save_case(entry, result, t, h)
            times.append(sum(t.values()))
            print(entry["case"], t, result["max_error"], flush=True)
        est = max(times) * 118
        write_json(
            pilot,
            dict(
                plan=h,
                cases=[e["case"] for e in smoke],
                times_s=times,
                forecast_s=est,
                **clock_info(run),
            ),
        )
        print(read_json(pilot), flush=True)
        return
    meta = read_json(pilot)
    check(meta["plan"] == h, "Pilot manifest")
    # Reload completed pilot rows and compare a fresh continuous evaluation byte for byte.
    saved, _ = checked_case(smoke[0], h)
    fresh, _ = score_case(smoke[0], run, index)
    check(canonical(saved) == canonical(fresh), "Resume parity")
    immutable(
        REPORT / "resume.json",
        dict(
            plan=h,
            case=smoke[0]["case"],
            scores=99,
            continuous=canonical(fresh),
            resumed=canonical(saved),
        ),
    )
    remaining = []
    for e in run["cases"]:
        if (ART / e["case"] / "receipt.json").exists():
            checked_case(e, h)
        else:
            remaining.append(e)
    checkpoints = []
    start = perf_counter()
    print("Resume parity passed. Remaining observations", len(remaining), flush=True)
    for i, e in enumerate(remaining, 1):
        budget(run, max(meta["times_s"]))
        result, t = score_case(e, run, index)
        save_case(e, result, t, h)
        if i % 10 == 0 or i == len(remaining):
            estimate = (perf_counter() - start) / i * (len(remaining) - i)
            point = dict(complete=120 - len(remaining) + i, forecast_s=estimate, **clock_info(run))
            print(point, flush=True)
            checkpoints.append(point)
            write_json(ART / "progress.json", checkpoints)
    receipts_by_case = {e["case"]: checked_case(e, h)[1] for e in run["cases"]}
    immutable(REPORT / "receipts.json", dict(plan=h, records=receipts_by_case))
    write_json(REPORT / "scoring.json", dict(checkpoints=checkpoints, **clock_info(run)))


def main():
    """Dispatch planning and scoring as separate stages of the archive analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "pilot", "score"])
    parser.add_argument("--start-utc", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.mode == "plan":
        plan(args.start_utc or utc())
    else:
        launch(args.mode)


if __name__ == "__main__":
    main()
