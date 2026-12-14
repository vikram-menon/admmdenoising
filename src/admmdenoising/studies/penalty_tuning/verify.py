"""Offline replay from receipts and linear arrays, independent of inference workers."""

import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    digest,
    immutable,
    now,
    read_json,
    sha256,
    verify,
)
from admmdenoising.studies.intermediate_training.scores import score
from admmdenoising.studies.intermediate_training.tables import table
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.spatial_placement.cpu import image_check, trace_check
from admmdenoising.studies.spatial_placement.verify import independent

from .cpu import arms, cache_item, paths, read_job, reader_for, weight
from .design import (
    ARMS,
    CFG,
    DEV,
    ID,
    ORDER,
    OUT,
    REFS,
    SEEDS,
    SETTINGS,
    TEST,
    WORK,
    checked_run,
    guarded,
    hashes,
    progress,
)


def save(path, rows):
    """Write a verified ledger to its resolved output path."""
    check(path.resolve().is_relative_to(OUT.resolve()), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return table(str(path.resolve()), rows)


def blocks(split):
    """Require all development blocks or just the fixed transfer block."""
    check(split in (DEV, TEST), split)
    return ["archive"] + ORDER if split == DEV else ["fixed"]


def check_block(reader, run, split, block, pin):
    """Rebuild W, C and targets once per case. Rescore saved bytes and recompute signed masks."""
    signed = read_json(OUT / split / (block + "-block.json"))
    expected = arms(split, block, reader)
    worst = Counter()
    new = reused = 0
    receipts = {}
    for e in reader.cases:
        bundle = reader.load(e)
        y = bundle["beauty"]
        m = Maps(bundle)
        c = m.conditioning("spatial", 15)[0]
        ch, raw = digest(c), digest(y)
        weights = {k: weight(m, k) for k in expected if k != "O"}
        refs = reader.targets(e)
        targets = {k: digest(v) for k, v in refs.items()}
        check(
            list(refs) == REFS
            and all(
                t.dtype == np.float64 and np.isfinite(t).all() and t.shape == (256, 256, 3)
                for t in refs.values()
            )
            and np.array_equal(refs["mean"], 0.5 * (refs["A"] + refs["B"]))
            and targets["A"] != targets["B"],
            "Scoring targets",
        )
        for seed in SEEDS:
            key = e["case"] + "/" + str(seed)
            d = paths(split, block, e, seed)
            receipts[key] = verify(d / "receipt.json", signed["receipts"][key])
            rc, rec, images = read_job(split, block, e, seed, pin, expected)
            check(
                rec["targets"] == targets
                and set(images)
                == (
                    set()
                    if block == "archive"
                    else set(expected)
                    if split == DEV
                    else set(reader.missing)
                ),
                key,
            )
            old = reader.cached(e, seed, block)
            h = run["models"][f"mixed-{seed}-spatial"]["model_sha256"]
            o, first = cache_item(old, "O", ch, raw, h)
            check(first["target_hashes"] == targets, "First call targets")
            for k in expected:
                item = rec["items"][k]
                w, info = weights.get(k, (None, {}))
                if k in old:
                    z, source = cache_item(old, k, ch, raw, h, w)
                    check(
                        k not in images
                        and all(item[n] == v for n, v in source.items())
                        and item["target_hashes"] == targets,
                        (key, k, "cache"),
                    )
                    images[k] = z
                check(
                    item["prediction_sha256"] == image_check(images[k])
                    and item["input_digest"] == raw
                    and item["c_sha256"] == ch
                    and item["model_sha256"] == h
                    and item["direct_sha256"] == digest(o)
                    and item["first_source"] == first["source"]
                    and item["first_trace_sha256"] == canonical(first["trace"][0])
                    and item["trace_sha256"] == canonical(item["trace"])
                    and all(item[field] == value for field, value in info.items()),
                    (key, k, "identity"),
                )
                trace_check(item["trace"], 1 if k == "O" else 8)
                check(
                    all(
                        item["trace"][0][field] == first["trace"][0][field]
                        for field in ("denoiser_seconds", "clipped", "above_white", "negative")
                    ),
                    "Step one",
                )
            rows = {(r["key"], r["reference"]): r for r in rec["scores"]}
            actual, _ = score(images, y, refs)
            for row in actual:
                record = rows[row["key"], row["reference"]]
                check(row.keys() == record.keys(), "Score schema")
                for col, v in row.items():
                    if v is None or isinstance(v, (str, bool, int, np.integer, np.bool_)):
                        check(v == record[col], (key, col, "integer"))
                    else:
                        err = float(abs(v - record[col]))
                        check(err <= 1e-9, (key, col, err))
                        worst["score"] = max(worst["score"], err)
            discrepancy = independent(images, y, refs, rows)
            for k, v in discrepancy.items():
                worst[k] = max(worst[k], v)
            new += rc["new"]
            reused += rc["reused"]
    check(
        signed["receipts"] == receipts
        and signed["new"] == new
        and signed["reused"] == reused
        and new + reused == len(reader.cases) * len(SEEDS) * len(expected),
        block,
    )
    return dict(
        block=block,
        receipt_set=canonical(receipts),
        receipt_count=len(receipts),
        new=new,
        reused=reused,
        block_sha256=sha256(OUT / split / (block + "-block.json")),
        scores=3 * (new + reused),
        independent_max=dict(worst),
        tolerance=1e-9,
    )


def parity(split, reader):
    """Check selected cases against the archived parity run."""
    p = OUT / split / "parity.json"
    verify(p, read_json(p.with_suffix(".pin"))["digest"])
    meta = read_json(p)
    expected = [
        e["case"]
        for e in reader.cases
        if e["parent"] == reader.cases[0]["parent"] and e["repeat"] == 1
    ]
    check(
        meta["parity_only"]
        and len(expected) == 2
        and [r["case"] for r in meta["observations"]] == expected
        and meta["fresh"]["case"] == expected[0],
        "Pilot population",
    )
    labels = [
        f"{s}/{k}"
        for s in SEEDS
        for k in (["O", "S@0.5", "F@0.5", "P@0.5"] if split == DEV else ["O", "F@1"])
    ]
    cold = "62026/cold/" + ("S@0.5" if split == DEV else reader.settings[1])
    for r in meta["observations"] + [meta["fresh"]]:
        items = r["comparisons"]
        expected_labels = (labels if r != meta["fresh"] else ["62026/O"]) + [cold]
        check(
            sorted(i["label"] for i in items) == sorted(expected_labels)
            and all(all(i[k] <= limit for k, limit in CFG["tolerance"].items()) for i in items),
            "Parity",
        )
    check(
        all(i in meta["observations"][0]["comparisons"] for i in meta["fresh"]["comparisons"])
        and meta["total_calls"] == (178 if split == DEV else 94),
        "Replay support",
    )
    return meta


def stream(reader, run, split, pin, wait):
    """Validate blocks as their receipts arrive and track completion."""
    results = {}
    start = time.perf_counter()
    for block in blocks(split):
        receipt = OUT / split / (block + "-block.json")
        while wait and not receipt.exists():
            time.sleep(8)
        check(receipt.is_file(), "Incomplete block " + block)
        p = OUT / split / "checks" / (block + ".json")
        if wait and p.exists():
            info = read_json(p)
            verify(receipt, info["block_sha256"])
        else:
            info = check_block(reader, run, split, block, pin)
            immutable(p, info)
        results[block] = info
        print(
            "Rescored",
            block,
            info["scores"],
            "max error",
            max(info["independent_max"].values()),
            flush=True,
        )
    meta = parity(split, reader)
    info = dict(
        source=sha256(Path(__file__)),
        pin=pin,
        parity=sha256(OUT / split / "parity.json"),
        parity_exact=meta["exact"],
        checks=results,
        scores=sum(r["scores"] for r in results.values()),
    )
    path = OUT / split / "rescore.json"
    if not path.exists():
        immutable(
            path,
            dict(
                verified=info,
                command=sys.orig_argv,
                utc=now(),
                elapsed_with_wait_s=time.perf_counter() - start,
            ),
        )
    check(read_json(path)["verified"] == info, "Offline verification changed")
    return info


def export(split, reader, run, pin, proof):
    """Join verified block records into case, trace and prediction reuse tables."""
    out = OUT / split
    traces, ledgers, reuse = [], [], []
    sizes, steps = Counter(), Counter()
    seen, shared = set(), {}
    receipts = {b: read_json(out / (b + "-block.json"))["receipts"] for b in blocks(split)}
    methods = SETTINGS if split == DEV else reader.settings
    for e in reader.cases:
        for block in blocks(split):
            for seed in SEEDS:
                d = paths(split, block, e, seed)
                receipt = verify(d / "receipt.json", receipts[block][e["case"] + "/" + str(seed)])
                signed, rec, _ = read_job(
                    split, block, e, seed, pin, arms(split, block, reader), load_new=False
                )
                scores = {(r["key"], r["reference"]): r for r in rec["scores"]}
                for key in arms(split, block, reader):
                    m = rec["items"][key]
                    direct = key == "O"
                    trained = run["models"][f"mixed-{seed}-spatial"]
                    cached = m["source"] != ID
                    n = 1 if direct else 8
                    common = dict(
                        case=e["case"],
                        parent=e["parent"],
                        family=e["family"],
                        spp=e["spp"],
                        repeat=e["repeat"],
                        split=split,
                        render_seed=e["first_seed"],
                        training_seed=seed,
                        block=block,
                        distribution="mixed",
                        conditioning="spatial",
                        arm=key,
                        method=key,
                        solver="single" if direct else ARMS[key[0]],
                        rho=None if direct else key[2:],
                    )
                    identity = dict(
                        source=m["source"],
                        prediction=m["prediction"],
                        array=m["array"],
                        archive_sha256=m["archive_sha256"],
                        prediction_sha256=m["prediction_sha256"],
                        source_receipt_sha256=m.get("receipt_sha256", receipt),
                        e13_receipt_sha256=receipt,
                        trace_sha256=m["trace_sha256"],
                        input_digest=m["input_digest"],
                        first_source=m["first_source"],
                        direct_sha256=m["direct_sha256"],
                        first_trace_sha256=m["first_trace_sha256"],
                        model=trained["id"],
                        model_sha256=m["model_sha256"],
                        checkpoint_sha256=trained["checkpoint_sha256"],
                        c_sha256=m["c_sha256"],
                        w_sha256=m["w_sha256"],
                    )
                    if cached:
                        reuse.append(
                            dict(
                                **common,
                                **identity,
                                step=n,
                                target_mean=rec["targets"]["mean"],
                                target_A=rec["targets"]["A"],
                                target_B=rec["targets"]["B"],
                            )
                        )
                    sizes[key] += 1
                    steps["reused" if cached else "new"] += n
                    # Every penalty for a particular fit and observation
                    # should start from the same network, noise field and
                    # first call, even when a later step came from a cache.
                    group = e["case"], seed
                    first = (
                        m["input_digest"],
                        m["direct_sha256"],
                        m["first_trace_sha256"],
                        m["c_sha256"],
                        m["model_sha256"],
                    )
                    check(shared.setdefault(group, first) == first, "Within-fit pair identity")
                    for step in m["trace"]:
                        row = dict(
                            **common,
                            trace_sha256=m["trace_sha256"],
                            cached=cached or step["step"] == 1,
                        )
                        for field in (
                            "step",
                            "primal_rms",
                            "dual_rms",
                            "x_change_rms",
                            "z_change_rms",
                            "u_change_rms",
                            "negative",
                            "above_white",
                            "clipped",
                            "denoiser_seconds",
                            "solver_seconds",
                        ):
                            row[field] = step.get(field)
                        traces.append(row)
                    for ref in REFS:
                        unique = e["case"], seed, key, ref
                        check(unique not in seen, unique)
                        seen.add(unique)
                        ledgers.append(
                            dict(
                                **common,
                                **identity,
                                run=ID,
                                status="ok",
                                cached=cached,
                                step=n,
                                sigma_255=15,
                                alpha_C=0.9,
                                alpha_W=0 if direct else CFG["alpha_W"][key[0]],
                                variant=key[0],
                                replicate=None,
                                last_seed=e["last_seed"],
                                input_sha256=e["input_sha256"],
                                manifest_sha256=e["manifest_sha256"],
                                ref_a_sha256=e["ref_a_sha256"],
                                ref_b_sha256=e["ref_b_sha256"],
                                target_sha256=rec["targets"][ref],
                                logical_solver_s=m["trace"][-1]["solver_seconds"],
                                job_s=signed["elapsed_s"],
                                job_score_s=signed["score_s"],
                                w_mean=m.get("w_mean"),
                                w_min=m.get("w_min"),
                                w_max=m.get("w_max"),
                                new_calls=0 if cached else 7,
                                **scores[key, ref],
                            )
                        )
    expected = CFG["expected"][split]
    pairs = expected["pairs"]
    new = 5400 if split == DEV else len(reader.missing) * 360
    check(
        sizes == {k: pairs for k in methods}
        and len(shared) == pairs
        and len(reader.cases) * 3 == pairs,
        "Per-arm coverage",
    )
    check(
        len(reuse) == pairs * len(methods) - new
        and steps["new"] == 8 * new
        and len(traces) == sum(steps.values())
        and len(ledgers) == len(seen) == proof["scores"] == 3 * sum(sizes.values())
        and sum(not r["cached"] for r in traces) == new * 7,
        "Coverage mismatch",
    )
    names = ["per-case.csv.gz", "traces.csv.gz", "reuse.csv"]
    for name, rows in zip(names, (ledgers, traces, reuse), strict=True):
        save(out / name, rows)
    if split == TEST:
        names.append("roles.csv")
    names += ["rescore.json", "parity.json", "parity.pin"] + [
        b + "-block.json" for b in blocks(split)
    ]
    names += ["checks/" + b + ".json" for b in blocks(split)]
    coverage = dict(
        split=split,
        observations=len(reader.cases),
        parents=len({e["parent"] for e in reader.cases}),
        predictions=sum(sizes.values()),
        reused=len(reuse),
        new=new,
        scores=len(ledgers),
        new_scores=3 * new,
        reused_by_source=dict(Counter(r["source"] for r in reuse)),
        by_method=dict(sizes),
        new_calls=new * 7,
        new_steps=steps["new"],
        all_trace_rows=len(traces),
        unique_scores=len(seen),
        missing=[],
        duplicate_keys=0,
        files=hashes([out / n for n in names]),
        independent_rescores=proof["scores"],
    )
    immutable(out / "coverage.json", coverage)
    print(split, "complete coverage", len(seen), "scores", steps, flush=True)


def main():
    """Bind verification to the run or transfer digest for the selected split."""
    action, split = sys.argv[1:]
    check(
        split in (DEV, TEST) and action in ("stream", "offline"),
        "Expected stream/offline and split",
    )
    cv2.setNumThreads(1)
    run = checked_run()
    reader = reader_for(split, run)
    pin = sha256(OUT / ("run.json" if split == DEV else "transfer-lock.json"))
    proof = stream(reader, run, split, pin, action == "stream")
    export(split, reader, run, pin, proof)


if __name__ == "__main__":
    guarded(main)
