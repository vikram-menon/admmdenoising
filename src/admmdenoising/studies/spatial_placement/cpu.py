"""Run only E12. One job holds paired fits and maps for one case of one block."""

import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform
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
from admmdenoising.studies.sample_statistics.engine import continuation, forward

from .design import (
    BLOCKS,
    CFG,
    DEV,
    GROUPS,
    ID,
    OUT,
    REFS,
    SEEDS,
    TEST,
    WORK,
    checked_run,
    gate,
    guarded,
    progress,
)
from .dev import Development, plan
from .maps import Observation, condition


def get_reader(split, run):
    """Open the development or gated transfer reader for this split."""
    if split == DEV:
        return Development(run)
    check(split == TEST, split)
    gate()
    from .transfer import Transfer

    return Transfer(run)


def setup(split):
    """Bind each CPU worker to the split, source reader and run digest."""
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
    READER = get_reader(split, RUN)
    PIN = sha256(OUT / "run.json") if split == DEV else sha256(OUT / "transfer-lock.json")


@lru_cache(maxsize=3)
def models(seed):
    """Load both conditioning variants for a single paired training seed."""
    tag = f"mixed-{seed}"
    row = RUN["models"][tag + "-spatial"]
    verify(Path(row["checkpoint"]), row["checkpoint_sha256"])
    obj, info = verified_pair(tag)
    nets = model_pair(obj)
    for g, net in nets.items():
        model = RUN["models"][tag + "-" + g]
        check(
            info["sha256"] == model["checkpoint_sha256"]
            and info["model"][g] == model["model_sha256"]
            and info["order_sha256"] == model["draw_sha256"]
            and not net.training
            and all(x.dtype == torch.float32 and x.device.type == "cpu" for x in net.parameters()),
            tag,
        )
    return nets


@contextmanager
def network(net, c):
    """Scope the network output hook to one fixed conditioning field."""
    encoded = []

    def hook(module, args, output):
        """Retain the most recent encoded tensor for clipping diagnostics."""
        encoded[:] = [output.detach().numpy()]

    handle = net.register_forward_hook(hook)
    try:
        fn = FFDNetDenoiser(net, HDRTransform(0.12, 4.0), c)
        with np.errstate(over="raise", invalid="raise", divide="raise"), torch.inference_mode():
            yield fn, encoded
    finally:
        handle.remove()


def image_check(z):
    """Check prediction dimensions and values before hashing the RGB bytes."""
    check(
        z.shape == (256, 256, 3)
        and z.dtype == np.float32
        and np.isfinite(z).all()
        and z.min() >= 0
        and z.max() <= 4.00001,
        "Invalid linear prediction",
    )
    return digest(z)


def trace_check(trace, n):
    """Validate solver steps and the range of per-call diagnostic fractions."""
    check(
        len(trace) == n and [v["step"] for v in trace] == list(range(1, n + 1)), "Incomplete steps"
    )
    for v in trace:
        check(
            all(
                np.isfinite(v[k]) and 0 <= v[k] <= 1 for k in ("above_white", "negative", "clipped")
            )
            and np.isfinite(v["denoiser_seconds"])
            and np.isfinite(v["solver_seconds"]),
            v,
        )
        if n > 1:
            check(
                all(
                    np.isfinite(v[k]) and v[k] >= 0
                    for k in (
                        "primal_rms",
                        "dual_rms",
                        "x_change_rms",
                        "z_change_rms",
                        "u_change_rms",
                    )
                ),
                v,
            )


def check_cache(old, g, k, ch, raw, model, w=None):
    """Check input, model, conditioning and penalty identities before reusing pixels."""
    z, m = old[g, k]
    check(
        m["prediction_sha256"] == image_check(z)
        and m["input_digest"] == raw
        and m["c_sha256"] == ch
        and m["model_sha256"] == model["model_sha256"]
        and m["direct_sha256"] == digest(old[g, "O"][0])
        and m["w_sha256"] == (digest(w) if w is not None else None),
        (g, k, "cache identity"),
    )
    trace_check(m["trace"], 1 if k == "O" else 8)
    return z, m


def compare(label, z, other):
    """Report byte equality separately from floating-point replay errors."""
    a, b = image_check(z), image_check(other)
    d = z.astype(float) - other
    err = dict(rgb_rms=float(np.sqrt(np.mean(d * d))), rgb_max=float(np.abs(d).max()))
    check(all(err[k] <= CFG["tolerance"][k] for k in err), (label, err))
    return dict(label=label, actual=a, expected=b, exact=a == b, **err)


def smoke(args):
    """No production cells or target access. Two full, independent execution paths."""
    idx, fresh = args
    e = READER.cases[idx]
    t = perf_counter()
    bundle = READER.load(e)
    obs = Observation(bundle, BLOCKS["A" if SPLIT == DEV else "C"])
    raw = digest(obs.y)
    comparisons, calls = [], 0
    for seed in SEEDS[:1] if fresh else SEEDS:
        old = READER.cached(e, seed, parity=True)
        for g in GROUPS[:1] if fresh else GROUPS:
            model = RUN["models"][f"mixed-{seed}-{g}"]
            c, ch = condition(obs.m, g)
            o, meta = check_cache(old, g, "O", ch, raw, model)
            label = f"{seed}/{g}/"
            with network(models(seed)[g], c) as (fn, enc):
                direct, first = forward(fn, obs.y, enc)
                comparisons.append(compare(label + "O", direct, o))
                calls += 1
                if not fresh:
                    for k in ["S", "F", "P"] if SPLIT == DEV else ["F1"]:
                        w = obs.fixed[k][0] if SPLIT == DEV else obs.m.weight("firefly", 1.0, 0.9)
                        archive, _ = check_cache(old, g, k, ch, raw, model, w)
                        ((_, z, tr),) = continuation(obs.y, o, meta["trace"][0], w, [8], fn, enc)
                        trace_check(tr, 8)
                        comparisons.append(compare(label + k, z, archive))
                        calls += 7
                if seed == SEEDS[0] and g == "spatial":
                    w = obs.fixed["shift-64-64"][0]
                    ((_, z, tr),) = continuation(obs.y, o, meta["trace"][0], w, [8], fn, enc)
                    trace_check(tr, 8)
                    # Full cold loop with the specified exact x1=y convention.
                    x = obs.y
                    z0 = fn(x)
                    u = x - z0
                    weight = w[..., None]
                    for _ in range(7):
                        x = (obs.y + weight * (z0 - u)) / (np.float32(1) + weight)
                        z0 = fn(x + u)
                        u = u + (x - z0)
                    comparisons.append(compare(label + "cold/shift-64-64", z0, z))
                    calls += 15
    return dict(case=e["case"], comparisons=comparisons, calls=calls, wall_s=perf_counter() - t)


def paths(split, block, e):
    """Resolve the storage folder for one observation and workload block."""
    return WORK / split / block / e["case"]


def save_npz(p, arrays):
    """Publish an array bundle and return the stored file digest."""
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            check(
                set(f.files) == set(arrays)
                and all(digest(f[k]) == digest(a) for k, a in arrays.items()),
                p,
            )
    else:
        tmp = p.with_suffix(".pending.npz")
        np.savez(tmp, **arrays)
        tmp.replace(p)
    return sha256(p)


def keys(block):
    """Enumerate the expected array names across seeds, groups and map variants."""
    return [f"{s}_{g}_{k}" for s in SEEDS for g in GROUPS for k in BLOCKS[block][g]]


def read_job(split, block, e, pin, arrays=True):
    """Verify the receipt and return case metadata and optional image and map arrays."""
    d = paths(split, block, e)
    signed = read_json(d / "receipt.json")
    verify(d / "record.json", signed["record"])
    rec = read_json(d / "record.json")
    check(
        rec["pin"] == pin and rec["entry"] == e and rec["block"] == block and e["split"] == split, d
    )
    expected = keys(block)
    check(
        set(rec["items"]) == set(expected)
        and len(rec["scores"]) == 3 * len(expected)
        and {(r["key"], r["reference"]) for r in rec["scores"]}
        == {(k, r) for k in expected for r in REFS},
        d,
    )
    maps, imgs = {}, {}
    if arrays:
        for name, output, field, selection in (
            ("maps", maps, "w_sha256", [k for k in expected if not k.endswith("_O")]),
            (
                "linear",
                imgs,
                "prediction_sha256",
                [k for k in expected if rec["items"][k]["source"] == ID],
            ),
        ):
            p = d / (name + ".npz")
            verify(p, rec[name + "_sha256"])
            with np.load(p, allow_pickle=False) as data:
                check(set(data.files) == set(selection), d)
                for k in selection:
                    a = output[k] = data[k]
                    check(digest(a) == rec["items"][k][field], (p, k))
                    if name == "linear":
                        image_check(a)
    return signed, rec, imgs, maps


def compute(args):
    """Compute all paired settings for one case or reuse the validated block."""
    block, idx = args
    check(block in (("A", "B") if SPLIT == DEV else ("C",)), block)
    e = READER.cases[idx]
    d = paths(SPLIT, block, e)
    if (d / "receipt.json").exists():
        return read_job(SPLIT, block, e, PIN)[0]
    start = perf_counter()
    obs = Observation(READER.load(e), BLOCKS[block])
    raw = digest(obs.y)
    weights, images, items, new = {}, {}, {}, {}
    out = d / "linear.npz"
    for s in SEEDS:
        old = READER.cached(e, s)
        for g in GROUPS:
            names = BLOCKS[block][g]
            c, ch = condition(obs.m, g)
            model = RUN["models"][f"mixed-{s}-{g}"]
            o, direct = check_cache(old, g, "O", ch, raw, model)
            first = direct["trace"][0]
            with network(models(s)[g], c) as (fn, enc):
                matrices = {k: (w, info) for k, w, info in obs.weights(names, o)}
                for k in names:
                    key = f"{s}_{g}_{k}"
                    w, info = matrices.get(k, (None, None))
                    if w is not None:
                        weights[key] = w
                    if (g, k) in old:
                        z, meta = check_cache(old, g, k, ch, raw, model, w)
                        meta = meta.copy()
                    else:
                        check(k != "O" and (block == "C" or k not in ("P", "F", "S")), key)
                        ((_, z, tr),) = continuation(obs.y, o, first, w, [8], fn, enc)
                        trace_check(tr, 8)
                        meta = dict(
                            source=ID,
                            prediction=out.as_posix(),
                            array=key,
                            trace=tr,
                            c_sha256=ch,
                            input_digest=raw,
                            w_sha256=info["w_sha256"],
                            direct_sha256=direct["prediction_sha256"],
                            prediction_sha256=image_check(z),
                            model_sha256=model["model_sha256"],
                        )
                        new[key] = z
                    # Recheck shared inputs after every variant. An in-place mutation could change
                    # later predictions while leaving the current one apparently valid.
                    check(
                        digest(obs.y) == raw
                        and digest(o) == direct["prediction_sha256"]
                        and digest(np.broadcast_to(fn.sigma.numpy().squeeze(), (256, 256))) == ch
                        and (w is None or digest(w) == info["w_sha256"] == meta["w_sha256"]),
                        "Mutation",
                    )
                    images[key] = z
                    items[key] = dict(
                        **meta,
                        map_info=info,
                        first_source=direct["source"],
                        first_trace_sha256=canonical(first),
                        trace_sha256=canonical(meta["trace"]),
                    )
    elapsed = perf_counter() - start
    # Targets are first loaded here, after all predictions for this block/case.
    refs = READER.targets(e)
    h = {n: digest(v) for n, v in refs.items()}
    check(all(m.get("target_hashes", h) == h for m in items.values()), "Archive targets")
    scores, score_s = score(images, obs.y, refs)
    d.mkdir(parents=True, exist_ok=True)
    archive = save_npz(out, new)
    wh = save_npz(d / "maps.npz", weights)
    for k in new:
        items[k]["archive_sha256"] = archive
    record = dict(
        entry=e,
        pin=PIN,
        block=block,
        items=items,
        scores=scores,
        targets=h,
        linear_sha256=archive,
        maps_sha256=wh,
        shared_map_s=obs.build_s,
        components_s=obs.m.times,
    )
    rh = immutable(d / "record.json", record)
    signed = dict(
        record=rh,
        utc=now(),
        new=len(new),
        reused=len(items) - len(new),
        elapsed_s=perf_counter() - start,
        score_s=score_s,
        build_infer_s=elapsed,
        bytes=sum(f.stat().st_size for f in d.iterdir()),
    )
    immutable(d / "receipt.json", signed)
    check(read_job(SPLIT, block, e, PIN)[0] == signed, d)
    return signed


def pilot(pool, split, indices):
    """Require replay agreement on the designated cases before production work."""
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


def execute(pool, split, cases, block, indices, extra):
    """Collect one receipt per case and record the completed block."""
    dest = OUT / split / (block + "-block.json")
    prev = read_json(dest) if dest.exists() else None
    jobs = [(block, i) for i in indices + [i for i in range(len(cases)) if i not in indices]]
    total = {"A": 1800, "B": 3240, "C": 2160 + extra}[block]
    later = {"A": 5400, "B": 2160, "C": 0}[block]
    stages = [progress(block + " start", 0, total, remaining=total + later)]
    t = perf_counter()
    complete, used, hits = 0, 0, 0
    receipts = {}
    for batch in (jobs[:2], jobs[2:]):
        for (name, i), rc in zip(batch, pool.map(compute, batch), strict=True):
            e = cases[i]
            f = paths(split, name, e) / "receipt.json"
            receipts[e["case"]] = sha256(f)
            if prev:
                check(prev["receipts"][e["case"]] == receipts[e["case"]], f)
            complete += rc["new"]
            hits += rc["reused"]
            used += rc["bytes"]
            n = len(receipts)
            if n == 2 or n % 4 == 0 or n == len(jobs):
                stages.append(
                    progress(
                        block + (" pilot" if n == 2 else ""),
                        complete,
                        total,
                        perf_counter() - t,
                        used,
                        total - complete + later,
                    )
                )
                write_json(WORK / (block + "-progress.json"), stages)
        if len(batch) == 2:
            check(all(r["record"] for r in pool.map(compute, batch)), "Pilot resume")
    check(complete == total and hits + complete == len(keys(block)) * len(cases), block)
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
            ),
        )
    print(block, "verified receipts", len(receipts), "cache", hits, flush=True)


def main():
    """Schedule development or transfer blocks under the appropriate run record."""
    (split,) = sys.argv[1:]
    check(split in (DEV, TEST), split)
    extra = 0
    if split == DEV:
        run = plan()
        cases = run["entries"]
        blocks = ("A", "B")
    else:
        gate(record=True)
        from .transfer import prepare

        cases, extra = prepare(checked_run())
        blocks = ("C",)
    indices = [
        i for i, e in enumerate(cases) if e["parent"] == cases[0]["parent"] and e["repeat"] == 1
    ]
    check([cases[i]["spp"] for i in indices] == [8, 32], "Pilot")
    with ProcessPoolExecutor(2, initializer=setup, initargs=(split,)) as pool:
        pilot(pool, split, indices)
        for block in blocks:
            execute(pool, split, cases, block, indices, extra)


if __name__ == "__main__":
    guarded(main)
