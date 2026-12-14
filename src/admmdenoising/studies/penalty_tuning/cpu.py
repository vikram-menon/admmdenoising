"""Serial center blocks with two CPU workers. One atomic job per observation and fit."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    digest,
    immutable,
    now,
    read_json,
    sha256,
    verify,
    write_json,
)
from admmdenoising.studies.intermediate_training.eval import model_pair
from admmdenoising.studies.intermediate_training.models import verified_pair
from admmdenoising.studies.intermediate_training.scores import score
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, forward
from admmdenoising.studies.spatial_placement.cpu import image_check, network, save_npz, trace_check

from .design import (
    ARMS,
    CFG,
    DEV,
    ID,
    OLD_SETTINGS,
    ORDER,
    OUT,
    REFS,
    SEEDS,
    TEST,
    WORK,
    checked_run,
    guarded,
    plan,
    progress,
)
from .dev import Development, old_means


def reader_for(split, run):
    """Choose a development reader or the lock-gated transfer reader."""
    if split == DEV:
        return Development(run)
    check(split == TEST, split)
    from .lock import gate

    gate()
    from .transfer import Transfer

    return Transfer(run)


def setup(split):
    """Bind worker state to the current split and its approved run digest."""
    global RUN, READER, SPLIT, PIN
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    check(
        torch.get_num_threads() == 4
        and torch.get_num_interop_threads() == 1
        and torch.are_deterministic_algorithms_enabled(),
        "Worker policy",
    )
    RUN = checked_run()
    SPLIT = split
    READER = reader_for(split, RUN)
    # Development jobs use the original run manifest. Test jobs must also be tied to the penalties
    # chosen before transfer.
    PIN = sha256(OUT / ("run.json" if split == DEV else "transfer-lock.json"))


@lru_cache(maxsize=3)
def model(seed):
    """Restore the spatially conditioned network for one mixed-training seed."""
    tag = f"mixed-{seed}"
    row = RUN["models"][tag + "-spatial"]
    verify(Path(row["checkpoint"]), row["checkpoint_sha256"])
    obj, info = verified_pair(tag)
    nets = model_pair(obj)
    for g, net in nets.items():
        m = RUN["models"][tag + "-" + g]
        check(
            info["sha256"] == m["checkpoint_sha256"]
            and info["model"][g] == m["model_sha256"]
            and info["order_sha256"] == m["draw_sha256"]
            and not net.training
            and all(
                x.dtype == torch.float32
                and x.device.type == "cpu"
                and (x.ndim != 4 or x.is_contiguous(memory_format=torch.channels_last))
                for x in net.parameters()
            ),
            tag,
        )
    return nets["spatial"]


def weight(m, arm):
    """Build the requested penalty and record its range, mean and digest."""
    solver, r = arm.split("@")
    rho = float(r)
    w = m.weight(ARMS[solver], rho, CFG["alpha_W"][solver])
    mean, lo, hi = float(w.mean(dtype=float)), float(w.min()), float(w.max())
    check(
        w.dtype == np.float32
        and w.shape == (256, 256)
        and np.isfinite(w).all()
        and lo > 0
        and abs(mean - rho) < 1e-6
        and lo >= 0.1 * rho - 1e-6
        and hi <= 1.9 * rho + 1e-6,
        arm,
    )
    return w, dict(w_sha256=digest(w), w_mean=mean, w_min=lo, w_max=hi)


def compare(label, z, other):
    """Compare replayed pixels by exact identity and numerical discrepancy."""
    a, b = image_check(z), image_check(other)
    d = z.astype(float) - other
    err = dict(rgb_rms=float(np.sqrt(np.mean(d * d))), rgb_max=float(np.abs(d).max()))
    check(all(err[k] <= CFG["tolerance"][k] for k in err), (label, err))
    return dict(label=label, actual=a, expected=b, exact=a == b, **err)


def cache_item(old, arm, ch, raw, mhash, w=None):
    """Validate image, conditioning, checkpoint and map identities before reuse."""
    z, m = old[arm]
    check(
        m["prediction_sha256"] == image_check(z)
        and m["input_digest"] == raw
        and m["c_sha256"] == ch
        and m["model_sha256"] == mhash
        and m["direct_sha256"] == digest(old["O"][0])
        and m["w_sha256"] == (digest(w) if w is not None else None),
        (arm, "cache identity"),
    )
    trace_check(m["trace"], 1 if arm == "O" else 8)
    check(
        all(
            m["trace"][0][k] == v
            for k, v in old["O"][1]["trace"][0].items()
            if k in ("denoiser_seconds", "above_white", "negative", "clipped")
        ),
        "First trace",
    )
    return z, m.copy()


@lru_cache(maxsize=60)
def observation(idx):
    """Return the noisy frame and observation-derived maps without targets."""
    bundle = READER.load(READER.cases[idx])
    m = Maps(bundle)
    return bundle["beauty"], m, m.conditioning("spatial", 15)[0]


def smoke(args):
    """Replay selected calls and compare them with the cached predictions."""
    idx, fresh = args
    e = READER.cases[idx]
    start = perf_counter()
    y, m, c = observation(idx)
    ch, raw = digest(c), digest(y)
    comparisons, calls = [], 0
    for seed in SEEDS[:1] if fresh else SEEDS:
        old = READER.cached(e, seed, "parity")
        h = RUN["models"][f"mixed-{seed}-spatial"]["model_sha256"]
        o, meta = cache_item(old, "O", ch, raw, h)
        label = f"{seed}/"
        with network(model(seed), c) as (fn, enc):
            direct, _ = forward(fn, y, enc)
            comparisons.append(compare(label + "O", direct, o))
            calls += 1
            if not fresh:
                for arm in ["S@0.5", "F@0.5", "P@0.5"] if SPLIT == DEV else ["F@1"]:
                    w, _ = weight(m, arm)
                    archive, _ = cache_item(old, arm, ch, raw, h, w)
                    ((_, z, tr),) = continuation(y, o, meta["trace"][0], w, [8], fn, enc)
                    trace_check(tr, 8)
                    comparisons.append(compare(label + arm, z, archive))
                    calls += 7
            if seed == SEEDS[0]:
                arm = "S@0.5" if SPLIT == DEV else READER.settings[1]
                w, _ = weight(m, arm)
                ((_, z, tr),) = continuation(y, o, meta["trace"][0], w, [8], fn, enc)
                trace_check(tr, 8)
                z0 = fn(y)
                u = y - z0
                W = w[..., None]
                for _ in range(7):
                    x = (y + W * (z0 - u)) / (np.float32(1) + W)
                    z0 = fn(x + u)
                    u = u + (x - z0)
                comparisons.append(compare(label + "cold/" + arm, z0, z))
                calls += 15
    return dict(case=e["case"], comparisons=comparisons, calls=calls, wall_s=perf_counter() - start)


def paths(split, block, e, seed):
    """Separate jobs on disk by split, block, observation and training seed."""
    return WORK / split / block / e["case"] / str(seed)


def arms(split, block, reader):
    """Return only the settings permitted in this evaluation block."""
    if split == DEV:
        check(block == "archive" or block in ORDER, block)
        return OLD_SETTINGS if block == "archive" else [a + "@" + block for a in ARMS]
    check(split == TEST and block == "fixed", "Unlisted block")
    return reader.settings


def read_job(split, block, e, seed, pin, expected, load_new=True):
    """Verify a completed job and optionally recover its saved arrays."""
    d = paths(split, block, e, seed)
    signed = read_json(d / "receipt.json")
    verify(d / "record.json", signed["record"])
    rec = read_json(d / "record.json")
    check(
        rec["pin"] == pin
        and rec["entry"] == e
        and rec["block"] == block
        and e["split"] == split
        and rec["seed"] == seed
        and seed in SEEDS,
        d,
    )
    check(
        set(rec["items"]) == set(expected)
        and len(rec["scores"]) == 3 * len(expected)
        and {(r["key"], r["reference"]) for r in rec["scores"]}
        == {(k, r) for k in expected for r in REFS},
        d,
    )
    keys = {k for k in expected if rec["items"][k]["source"] == ID}
    check(signed["new"] == len(keys) and signed["reused"] + len(keys) == len(expected), d)
    imgs = {}
    if keys and load_new:
        p = d / "linear.npz"
        verify(p, rec["archive_sha256"])
        with np.load(p, allow_pickle=False) as data:
            check(set(data.files) == keys, d)
            for k in keys:
                z = imgs[k] = data[k]
                m = rec["items"][k]
                check(
                    image_check(z) == m["prediction_sha256"]
                    and m["array"] == k
                    and m["prediction"] == p.as_posix()
                    and m["archive_sha256"] == rec["archive_sha256"],
                    (p, k),
                )
    return signed, rec, imgs


def compute(args):
    """Compute missing settings for one observation and fit or reuse its receipt."""
    block, idx, seed = args
    e = READER.cases[idx]
    settings = arms(SPLIT, block, READER)
    d = paths(SPLIT, block, e, seed)
    if (d / "receipt.json").exists():
        return read_job(SPLIT, block, e, seed, PIN, settings)[0]
    t = perf_counter()
    y, m, c = observation(idx)
    ch, raw = digest(c), digest(y)
    old = READER.cached(e, seed, block)
    h = RUN["models"][f"mixed-{seed}-spatial"]["model_sha256"]
    o, direct = cache_item(old, "O", ch, raw, h)
    first = direct["trace"][0]
    images, items, new = {}, {}, {}
    out = d / "linear.npz"
    with network(model(seed), c) as (fn, enc):
        for arm in settings:
            w, info = weight(m, arm) if arm != "O" else (None, {})
            if arm in old:
                z, meta = cache_item(old, arm, ch, raw, h, w)
            else:
                check(
                    arm != "O" and block != "archive" and (SPLIT == DEV or arm in READER.missing),
                    arm,
                )
                ((_, z, tr),) = continuation(y, o, first, w, [8], fn, enc)
                trace_check(tr, 8)
                meta = dict(
                    source=ID,
                    prediction=out.as_posix(),
                    array=arm,
                    trace=tr,
                    c_sha256=ch,
                    input_digest=raw,
                    direct_sha256=direct["prediction_sha256"],
                    prediction_sha256=image_check(z),
                    model_sha256=h,
                )
                new[arm] = z
            check(
                digest(y) == raw
                and digest(o) == direct["prediction_sha256"]
                and digest(c) == ch
                and digest(np.broadcast_to(fn.sigma.numpy().squeeze(), (256, 256))) == ch
                and (w is None or digest(w) == info["w_sha256"]),
                "Mutation",
            )
            meta.update(info)
            images[arm] = z
            items[arm] = dict(
                **meta,
                first_source=direct["source"],
                first_trace_sha256=canonical(first),
                trace_sha256=canonical(meta["trace"]),
            )
    elapsed = perf_counter() - t
    refs = READER.targets(e)
    rh = {k: digest(v) for k, v in refs.items()}
    check(all(m.get("target_hashes", rh) == rh for m in items.values()), "Archive targets")
    scores, score_s = score(images, y, refs)
    if block == "archive":
        for row in scores:
            source = READER.ledger[e["case"], seed, row["key"]][row["reference"]]
            for k, v in row.items():
                if k in ("key", "reference"):
                    continue
                ok = (
                    (source[k] == ("" if v is None else str(v)))
                    if v is None or isinstance(v, (int, bool))
                    else abs(float(source[k]) - v) <= 1e-9
                )
                check(ok, (e["case"], seed, row["key"], k, v, source[k]))
    d.mkdir(parents=True, exist_ok=True)
    archive = save_npz(out, new) if new else None
    for k in new:
        items[k]["archive_sha256"] = archive
    record = dict(
        entry=e,
        seed=seed,
        pin=PIN,
        block=block,
        items=items,
        scores=scores,
        targets=rh,
        archive_sha256=archive,
    )
    # A crash between writing the record and receipt cannot create a second observation.
    if (d / "record.json").exists():
        prev = read_json(d / "record.json")
        check(
            prev["pin"] == PIN and prev["scores"] == scores and prev["archive_sha256"] == archive, d
        )
        record = prev
    value = immutable(d / "record.json", record)
    signed = dict(
        record=value,
        utc=now(),
        new=len(new),
        reused=len(items) - len(new),
        elapsed_s=perf_counter() - t,
        score_s=score_s,
        build_infer_s=elapsed,
        bytes=sum(f.stat().st_size for f in d.iterdir()),
    )
    immutable(d / "receipt.json", signed)
    check(read_job(SPLIT, block, e, seed, PIN, settings)[0] == signed, d)
    return signed


def pilot(pool, split, indices):
    """Run the parity cases before allowing a full block."""
    p = OUT / split / "parity.json"
    if p.exists():
        verify(p, read_json(p.with_suffix(".pin"))["digest"])
        return
    t = perf_counter()
    result = list(pool.map(smoke, [(i, False) for i in indices]))
    with ProcessPoolExecutor(1, initializer=setup, initargs=(split,)) as other:
        fresh = other.submit(smoke, (indices[0], True)).result()
    check(
        all(row in result[0]["comparisons"] for row in fresh["comparisons"]), "Fresh process replay"
    )
    data = dict(
        parity_only=True,
        observations=result,
        fresh=fresh,
        utc=now(),
        elapsed_s=perf_counter() - t,
        total_calls=sum(r["calls"] for r in result + [fresh]),
        exact=all(r["exact"] for a in result + [fresh] for r in a["comparisons"]),
    )
    immutable(p.with_suffix(".pin"), dict(digest=immutable(p, data)))
    print(split, "parity", data["exact"], data["elapsed_s"], flush=True)


def execute(pool, split, cases, block, indices, total):
    """Collect worker receipts in planned order and publish the completed block."""
    dest = OUT / split / (block + "-block.json")
    prev = read_json(dest) if dest.exists() else None
    jobs = [
        (block, i, s)
        for i in indices + [i for i in range(len(cases)) if i not in indices]
        for s in SEEDS
    ]
    later = (
        (len(ORDER) - ORDER.index(block) - 1) * 540
        if block in ORDER
        else (5400 if block == "archive" else 0)
    )
    stages = [progress(block + " start", 0, total, remaining=total + later)]
    t = perf_counter()
    complete, used, hits = 0, 0, 0
    receipts = {}
    scores = []
    for batch in (jobs[:6], jobs[6:]):
        for (name, i, s), rc in zip(batch, pool.map(compute, batch), strict=True):
            e = cases[i]
            d = paths(split, name, e, s)
            key = e["case"] + "/" + str(s)
            receipts[key] = sha256(d / "receipt.json")
            if prev:
                check(prev["receipts"][key] == receipts[key], key)
            if block == "archive":
                scores.extend(read_json(d / "record.json")["scores"])
            complete += rc["new"]
            hits += rc["reused"]
            used += rc["bytes"]
            n = len(receipts)
            if n == 6 or n % 30 == 0 or n == len(jobs):
                stages.append(
                    progress(
                        block + (" pilot" if n == 6 else ""),
                        complete + hits,
                        total,
                        perf_counter() - t,
                        used,
                        total - complete - hits + later,
                    )
                )
                write_json(WORK / (block + "-progress.json"), stages)
        if len(batch) == 6:
            check(all(r["record"] for r in pool.map(compute, batch)), "Pilot resume")
    check(complete + hits == total and len(receipts) == len(jobs), block)
    rebuilt = old_means(scores) if scores else None
    if rebuilt:
        print("E09s rebuilt", {a: v["q"] for a, v in rebuilt.items()}, flush=True)
    if not prev:
        immutable(
            dest,
            dict(
                utc=now(),
                command=sys.orig_argv,
                block=block,
                receipts=receipts,
                stages=stages,
                elapsed_s=perf_counter() - t,
                new=complete,
                reused=hits,
                bytes=used,
                rebuilt=rebuilt,
            ),
        )
    print(block, "verified receipts", len(receipts), "cache", hits, "new", complete, flush=True)


def main():
    """Run development centers or the fixed transfer settings for one split."""
    (split,) = sys.argv[1:]
    check(split in (DEV, TEST), split)
    if split == DEV:
        cases = plan()["entries"]
        blocks = [(r, 540) for r in ORDER]
    else:
        from .lock import gate

        gate(record=True)
        from .transfer import prepare

        cases, total = prepare(checked_run())
        blocks = [("fixed", total)]
    indices = [
        i for i, e in enumerate(cases) if e["parent"] == cases[0]["parent"] and e["repeat"] == 1
    ]
    check([cases[i]["spp"] for i in indices] == [8, 32], "Pilot")
    with ProcessPoolExecutor(2, initializer=setup, initargs=(split,)) as pool:
        if split == DEV:
            execute(pool, split, cases, "archive", indices, 1800)
        pilot(pool, split, indices)
        for block, total in blocks:
            execute(pool, split, cases, block, indices, total)


if __name__ == "__main__":
    guarded(main)
