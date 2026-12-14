"""Atomic local cases. Rescore verified arrays and retain physical prediction IDs."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from admmdenoising.studies.pooled_variance.metrics import measure, observation, rms
from admmdenoising.studies.sample_statistics.run import read_case, write_case

from .engine import Maps, array_hash, conditions, digest, execute, preprocessing, weight
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    ID,
    OIDNS,
    PREV,
    PRIOR,
    REPORT,
    canonical,
    load,
    read_json,
    require,
    sha256,
    verify_lock,
)


@lru_cache(None)
def previous(stage):
    """Verify the earlier stage receipts and their link to the E05 lock."""
    data = read_json(PREV / (stage + "-receipts.json"))
    plan = PREV / (stage + "-plan.json")
    require(plan, data["plan_sha256"])
    assert read_json(plan)["environment_sha256"] == sha256(PREV / "transfer-environment.json")
    if stage == "development":
        require(
            PREV / "development-receipts.json",
            read_json(PREV / "lock.json")["receipts"]["development"],
        )
    else:
        verify_lock()
        assert read_json(plan)["lock_sha256"] == sha256(PREV / "lock.json")
    reg = read_json(PREV / "method-registry.json")
    assert {x["method"]: x for x in read_json(plan)["methods"]} == {
        x["method"]: x for x in reg["methods"]
    }
    by_key = defaultdict(list)
    for label, k in reg["aliases"].items():
        by_key[k].append(label)
    return data, by_key


def saved(e, bundle, maps, pending, model, stages):
    """Reuse by full config, input, conditioning, penalty, archive and pixel hashes."""
    for stage in stages:
        if not pending:
            return
        earlier = stage in ("development", "audit")
        if earlier:
            if model not in ("1k-spatial", "1k-uniform", "frozen", "oidn"):
                continue
            receipts, labels = previous(stage)
            replay = read_json(REPORT / "pilot" / (model + ".json"))["rows"][0]["prior_exact"]
            if not set(pending).intersection(replay):
                continue
            folder = PRIOR / stage / e["case"]
            h = receipts["records"][e["case"]]
            ref = dict(
                entry=dict(e, run=PREV.name),
                schedule_sha256=receipts["plan_sha256"],
                env=sha256(PREV / "transfer-environment.json"),
            )
            source = PREV.name
        else:
            info = read_json(REPORT / "stages" / f"{model}-{stage}.json")
            if not set(pending).intersection(info["keys"]):
                continue
            folder = ART / model / stage / e["case"]
            h = info["records"][e["case"]]
            ref = dict(entry=e, schedule_sha256=info["plan"])
            source = ID
        require(folder / "receipt.json", h)
        rec = read_case(folder, ref)
        with np.load(folder / "arrays.npz", allow_pickle=False) as f:
            for row in rec["results"]:
                k = row["method"]
                if k not in pending or (earlier and k not in replay):
                    continue
                m = pending[k]
                assert row["status"] == "ok" and all(row[a] == v for a, v in m.items())
                assert row["input_digest"] == digest(bundle["beauty"])
                c, _ = conditions(maps, m)
                assert row["c_sha256"] == array_hash(c)
                assert row["w_sha256"] == array_hash(weight(maps, m))
                z = f[row["array"]]
                assert z.dtype == np.float32 and z.shape == bundle["beauty"].shape
                assert digest(z) == row["prediction_sha256"] and np.isfinite(z).all()
                if earlier and e["case"] == "glossy-gallery/08spp-r1":
                    assert digest(z) == replay[k]
                trace = rec["traces"].get(m["trajectory_id"], [])[: m["step"]]
                assert len(trace) == m["step"]
                if "scores" in row:
                    del row["scores"]
                row.update(
                    source_run=source,
                    source_stage=stage,
                    source_receipt=h,
                    source_alias="|".join(labels[k]) if earlier else k,
                )
                del pending[k]
                yield row, z, trace, preprocessing(bundle, m["solver"])[-1]


def output_rows(e, bundle, maps, methods, resources, model, stage):
    """Reuse verified outputs first and compute only the missing methods."""
    pending = {m["method"]: m for m in methods}
    assert len(pending) == len(methods)
    sources = []
    if stage == "matched":
        sources = ["direct", "grid", "boundary"]
        sources = [s for s in sources if (REPORT / "stages" / f"{model}-{s}.json").exists()]
    sources.append("audit" if e["split"] == AUDIT else "development")
    # Each accepted cache hit removes a method from pending. The remaining entries require a fresh
    # prediction on this observation.
    yield from saved(e, bundle, maps, pending, model, sources)
    # All E05-only controls (including repeats and blends) must have pilot parity.
    legacy = [m for m in pending.values() if m["solver"] in ("repeat", "blend")]
    if legacy:
        from admmdenoising.studies.pooled_variance.engine import predict

        yield from predict(bundle, legacy, *resources)
        for m in legacy:
            del pending[m["method"]]
    if pending:
        yield from execute(resources, bundle, pending.values(), maps)


def score(ev, image, changed):
    """Combine image errors and preprocessing diagnostics for the case ledger."""
    metrics, hdr = measure(ev, image, changed)
    return {
        **{
            k: metrics[k]
            for k in (
                "rgb_rmse",
                "q",
                "raw_rgb_rmse",
                "zero_denominator",
                "dim_n",
                "highlight_n",
                "dim_rmse",
                "dim_bias",
                "highlight_rmse",
                "highlight_bias",
                "lost_highlights",
                "changed_n",
                "changed_highlight_n",
            )
        },
        **{
            k: hdr[k]
            for k in (
                "raw_over_n",
                "target_over_n",
                "input_only_n",
                "target_only_n",
                "both_over_n",
                "raw_over_rgb_rmse",
                "target_over_rgb_rmse",
            )
        },
        "output_over_n": int((image.max(-1) > 4).sum()),
    }


def process(resources, model, stage, methods, e, plan_hash):
    """Resume a valid case or publish predictions, scores and a final receipt."""
    if e["split"] == AUDIT:
        verify_lock()
    folder = ART / model / stage / e["case"]
    ref = dict(entry=e, schedule_sha256=plan_hash)
    if (folder / "receipt.json").exists():
        record = read_case(folder, ref)
        assert {v["method"] for v in record["results"]} == {m["method"] for m in methods}
        return sha256(folder / "receipt.json")
    start = perf_counter()
    bundle, targets = load(e)
    maps = Maps(bundle)
    full = stage in ("matched", "locked")
    ev = dict(observation(bundle, targets)) if full else {}
    denom = {k: rms(bundle["beauty"] - v) for k, v in targets.items()}
    arrays = {}
    rec = dict(results=[], traces={}, target_sha256={k: digest(t) for k, t in targets.items()})
    for row, z, trace, changed in output_rows(e, bundle, maps, methods, resources, model, stage):
        key = row["prediction_sha256"][:24]
        if key in arrays:
            assert np.array_equal(z, arrays[key])
        arrays[key] = z
        row["array"] = key
        row["scores"] = {}
        tid = row["trajectory_id"]
        if len(trace) >= len(rec["traces"].get(tid, [])):
            rec["traces"][tid] = trace
        for refname, t in targets.items():
            if full:
                row["scores"][refname] = score(ev[refname], z, changed)
            else:
                err = rms(z - t)
                row["scores"][refname] = dict(
                    rgb_rmse=err,
                    q=err / denom[refname] if denom[refname] else None,
                    raw_rgb_rmse=denom[refname],
                    zero_denominator=not denom[refname],
                )
        rec["results"].append(row)
    assert len(rec["results"]) == len(methods)
    rec.update(peak_bytes=psutil.Process().memory_info().peak_wset, seconds=perf_counter() - start)
    write_case(folder, rec, arrays, ref)
    read_case(folder, ref)
    return sha256(folder / "receipt.json")
