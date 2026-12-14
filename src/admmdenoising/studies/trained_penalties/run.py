"""Fixed E11 CPU queue. One atomic case holds three consecutive S/F/P triples."""

import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta
from time import perf_counter

import cv2
import numpy as np
import torch

from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform
from admmdenoising.studies.bright_dark_errors.metrics import DisplayReference, Reference
from admmdenoising.studies.held_out_test import data as old
from admmdenoising.studies.intermediate_training.eval import model_pair
from admmdenoising.studies.intermediate_training.models import verified_pair
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, forward

from .sources import (
    LOCAL,
    NEW,
    REFS,
    SEEDS,
    TEST,
    C,
    check,
    digest,
    freeze,
    key,
    load,
    now,
    originals,
    path,
    read,
    sha256,
    validate_rgb,
    validate_trace,
    write,
)


def settings():
    """Check numerical and thread settings for repeatable CPU inference."""
    assert all(
        os.environ.get(k) == "1"
        for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(C["torch_intra"])
    torch.set_num_interop_threads(C["torch_inter"])
    cv2.setNumThreads(1)
    assert torch.get_num_threads() == 4 and torch.get_num_interop_threads() == 1


def network(seed, fit):
    """Verify a fit's checkpoint and restore its spatial network in evaluation mode."""
    check(fit["checkpoint"], fit["checkpoint_sha256"])
    obj, info = verified_pair(f"mixed-{seed}")
    assert (info["path"], info["sha256"], info["model"]["spatial"], info["order_sha256"]) == (
        fit["checkpoint"],
        fit["checkpoint_sha256"],
        fit["model_sha256"],
        fit["draw_sha256"],
    )
    net = model_pair(obj)["spatial"]
    assert not net.training and all(
        p.device.type == "cpu"
        and p.dtype == torch.float32
        and (p.ndim != 4 or p.is_contiguous(memory_format=torch.channels_last))
        for p in net.parameters()
    )
    return net


def init(run, lock):
    """Initialize the worker with the approved lock and exact test case order."""
    global H, V, READER, NETS
    settings()
    H, V = load(run)
    READER = old.Reader(TEST)
    assert H == lock and READER.cases == V["cases"]
    NETS = {s: network(s, V["models"][str(s)]) for s in SEEDS}


def maps(bundle):
    """Build the shared conditioning field and record each penalty's identity."""
    m = Maps(bundle)
    c, cost = m.conditioning("spatial", 15)
    assert c.shape == (256, 256) and c.dtype == np.float32 and np.isfinite(c).all()
    w, info = {}, {}
    for arm, solver in [*NEW.items(), ("F1", "firefly")]:
        rho = 1.0 if arm == "F1" else 0.5
        alpha = 0 if arm == "S" else 0.9
        t = perf_counter()
        a = m.weight(solver, rho, alpha)
        weight_s = perf_counter() - t
        mean = float(a.mean(dtype=float))
        assert a.shape == c.shape and a.dtype == np.float32 and np.isfinite(a).all()
        assert (
            a.min() > 0
            and 0.1 * rho - 1e-6 <= a.min() <= a.max() <= 1.9 * rho + 1e-6
            and abs(mean - rho) < 1e-6
        )
        w[arm] = a
        info[arm] = dict(
            algorithm=solver,
            w_sha256=digest(a),
            w_mean=mean,
            w_min=float(a.min()),
            w_max=float(a.max()),
            c_sha256=digest(c),
            conditioning_s=cost,
            weight_s=weight_s,
            **m.charges(solver, "spatial"),
        )
    return c, w, info


def parity(z, other):
    """Compare a replayed image against the registered pixel tolerances."""
    validate_rgb(z)
    validate_rgb(other)
    d = z.astype(float) - other
    err = dict(rgb_max=float(np.abs(d).max()), rgb_rms=float(np.sqrt(np.mean(d * d))))
    tests = dict(**err, exact=digest(z) == digest(other), actual=digest(z), expected=digest(other))
    assert all(err[k] <= bound for k, bound in C["tolerance"].items()), tests
    return tests


def cold(y, w, denoise):
    """Independent eight calls with exact x1=y, avoiding rounding (y+Wy)/(1+W)."""
    z, u, weight = y, np.zeros_like(y), w[..., None]
    for k in range(8):
        x = y if k == 0 else (y + weight * (z - u)) / (np.float32(1) + weight)
        z = denoise(x + u)
        validate_rgb(z)
        u = u + (x - z)
        assert np.isfinite(u).all()
    return z


@torch.inference_mode()
def infer(y, prior, records, mapped, nets, smoke=False):
    """Only low-spp inputs, their maps, paired fits and verified first calls enter."""
    c, weights, details = mapped
    images, new, replays = {}, {}, {}
    raw, ch = digest(y), digest(c)
    for seed in SEEDS:
        net = nets[seed]
        o, f1 = key("O", seed), key("F1", seed)
        direct = prior[o]
        first = records[o]["trace"][0]
        # A cached direct call can start a new trajectory only if the observation, noise field and
        # fitted network all match.
        assert records[o]["input_digest"] == raw and records[o]["c_sha256"] == ch
        assert records[o]["prediction_sha256"] == digest(direct)
        assert records[o]["model_sha256"] == records[f1]["model_sha256"]
        encoded = []

        def hook(module, args, output):
            """Retain the network output before decoding for the clipping trace."""
            encoded[:] = [output.detach().numpy()]

        with ExitStack() as stack, np.errstate(over="raise", invalid="raise", divide="raise"):
            stack.callback(net.register_forward_hook(hook).remove)
            t = perf_counter()
            denoise = FFDNetDenoiser(net, HDRTransform(0.12, 4.0), c)
            setup = perf_counter() - t
            for arm in NEW:
                k = key(arm, seed)
                a = weights[arm]
                t = perf_counter()
                ((_, z, trace),) = continuation(y, direct, first, a, [8], denoise, encoded)
                elapsed = perf_counter() - t
                validate_rgb(z)
                validate_trace(trace)
                assert digest(y) == raw and digest(direct) == records[o]["prediction_sha256"]
                assert digest(c) == ch == digest(denoise.sigma.numpy().squeeze())
                assert digest(a) == details[arm]["w_sha256"]
                if arm == "S":
                    assert trace[1]["z_change_rms"] > 0 and not np.array_equal(z, direct)
                images[k] = z
                new[k] = dict(
                    **details[arm],
                    trace=trace,
                    step=8,
                    setup_s=setup,
                    continuation_s=elapsed,
                    fresh_denoiser_s=sum(r["denoiser_seconds"] for r in trace[1:]),
                    cached_step_s=first["denoiser_seconds"],
                    direct_sha256=digest(direct),
                    input_digest=raw,
                    prediction_sha256=digest(z),
                    output_min=float(z.min()),
                    output_max=float(z.max()),
                    above_white_pixels=int((z.max(-1) > 4).sum()),
                    status="ok",
                )
            if smoke:
                t = perf_counter()
                d, m = forward(denoise, y, encoded)
                ((_, fire, tr),) = continuation(y, d, m, weights["F1"], [8], denoise, encoded)
                validate_trace(tr)
                replays[str(seed)] = dict(
                    direct=parity(d, direct),
                    firefly_1=parity(fire, prior[f1]),
                    cold_P=parity(cold(y, weights["P"], denoise), images[key("P", seed)]),
                    seconds=perf_counter() - t,
                    redundant_calls=16,
                )
    return images, new, replays


def score(images, y, refs):
    """Measure every arm on the same mean and individual reference images."""
    assert list(refs) == REFS and np.array_equal(refs["mean"], (refs["A"] + refs["B"]) / 2)
    scored = {}
    for ref, t in refs.items():
        ev, display = Reference(y, t), DisplayReference(t)
        scored[ref] = {}
        for k, z in images.items():
            transitions, regional = ev.score(z)
            a = dict(**transitions, **regional, **display.score(z))
            assert a["pixels"] == 65536 and not a["dim_empty"] and not a["highlight_empty"]
            assert all(np.isfinite(v) for v in a.values() if v is not None)
            scored[ref][k] = a
    return scored


def directory(v, e):
    """Locate a case within this run's local prediction tree."""
    return LOCAL / v["run"] / TEST / e["case"]


def restore(v, h, e):
    """Validate the saved case and load its prediction arrays."""
    d = directory(v, e)
    receipt = read(d / "receipt.json")
    assert receipt["lock"] == h
    check(d / "record.json", receipt["record"])
    r = read(d / "record.json")
    assert r["lock"] == h and e == r["case"]
    assert set(r["scores"]) == set(r["targets"]) == set(REFS)
    assert all(set(a) == set(v["methods"]) for a in r["scores"].values())
    check(d / "linear.npz", r["archive_sha256"])
    images = {}
    with np.load(d / "linear.npz", allow_pickle=False) as saved:
        assert len(saved.files) == 9 and set(saved.files) == set(r["predictions"]) == {
            key(arm, s) for s in SEEDS for arm in NEW
        }
        for k, meta in r["predictions"].items():
            z = saved[k]
            validate_rgb(z)
            assert digest(z) == meta["prediction_sha256"]
            validate_trace(meta["trace"])
            images[k] = z
    return r, images


def compute(job):
    """Resume a completed job or infer and score the missing case."""
    i, mode = job
    e = V["cases"][i]
    d = directory(V, e)
    start = perf_counter()
    if (d / "receipt.json").exists() and mode != "fresh":
        r, _ = restore(V, H, e)
        assert mode != "pilot" or len(r["parity"]) == 3
        return dict(
            receipt=sha256(d / "receipt.json"),
            cached=True,
            seconds=r["seconds"],
            replay=r["parity"],
        )
    b = READER.load(e)
    mapped = maps(b)
    old_images, meta = originals(V, e, b, mapped[0], mapped[1]["F1"])
    images, new, replays = infer(b["beauty"], old_images, meta, mapped, NETS, mode == "pilot")
    if mode == "fresh":
        r, prev = restore(V, H, e)
        checks = {k: parity(z, prev[k]) for k, z in images.items()}
        return dict(
            pid=os.getpid(), seconds=perf_counter() - start, checks=checks, redundant_calls=63
        )
    t = perf_counter()
    refs = READER.targets(e)
    scores = score({**old_images, **images}, b["beauty"], refs)
    score_s = perf_counter() - t
    d.mkdir(parents=True, exist_ok=True)
    archive = d / "linear.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as prev:
            assert set(prev.files) == set(images) and all(
                np.array_equal(z, prev[k]) for k, z in images.items()
            )
    else:
        pending = d / "linear.pending.npz"
        np.savez(pending, **images)
        pending.replace(archive)
    if (d / "record.json").exists():
        previous = read(d / "record.json")
        assert previous["case"] == e and previous["lock"] == H and previous["scores"] == scores
        assert previous["archive_sha256"] == sha256(archive)
        rh = sha256(d / "record.json")
    else:
        rh = write(
            d / "record.json",
            dict(
                case=e,
                lock=H,
                archive_sha256=sha256(archive),
                predictions=new,
                targets={k: digest(z) for k, z in refs.items()},
                scores=scores,
                parity=replays,
                utc=now(),
                seconds=perf_counter() - start,
                score_s=score_s,
                pid=os.getpid(),
            ),
        )
    receipt = write(d / "receipt.json", dict(lock=H, record=rh))
    r, restored = restore(V, H, e)
    assert all(np.array_equal(z, restored[k]) for k, z in images.items())
    return dict(receipt=receipt, cached=False, seconds=r["seconds"], replay=r["parity"])


def progress(run, start, n, rate, label):
    """Estimate remaining work and record throughput for the current stage."""
    elapsed = time.time() - datetime.fromisoformat(start).timestamp()
    remaining = (1080 - n) / rate if rate else max(0, C["estimated_minutes"][1] - 15 - elapsed / 60)
    eta = datetime.now().astimezone() + timedelta(
        minutes=remaining + C["verification_reserve_minutes"]
    )
    used = sum(
        p.stat().st_size for d in (LOCAL / run, path(run)) for p in d.rglob("*") if p.is_file()
    )
    data = dict(
        stage=label,
        utc=now(),
        elapsed_s=round(elapsed, 2),
        completed=n,
        expected=1080,
        predictions_min=round(rate, 2),
        GB=round(used / 1e9, 3),
        free_GB=round(shutil.disk_usage(".").free / 1e9, 2),
        finish_including_15min=eta.isoformat(timespec="seconds"),
    )
    print(data, flush=True)
    write(LOCAL / run / "progress.json", data, replace=True)
    return data


def run_queue(run, start=None):
    """Create or resume the case queue and require pilot agreement before scaling."""
    out = path(run)
    t0 = perf_counter()
    if not (out / "run.json").exists():
        start = start or now()
        progress(run, start, 0, 0, "preflight")
        freeze(run, start)
    h, v = load(run)
    start = v["start_utc"]
    entries = v["cases"]
    p = out / "pilot.json"
    pilot = [
        i for i, e in enumerate(entries) if e["parent"] == entries[0]["parent"] and e["repeat"] == 1
    ]
    assert pilot == [0, 3]
    if not p.exists():
        t = perf_counter()
        with ProcessPoolExecutor(2, initializer=init, initargs=(run, h)) as pool:
            a = list(pool.map(compute, [(i, "pilot") for i in pilot]))
        wall = perf_counter() - t
        rate = (
            18
            * 60
            / sum(max(0, x["seconds"] - sum(r["seconds"] for r in x["replay"].values())) for x in a)
            * 2
        )
        progress(run, start, 18, rate, "pilot")
        t = perf_counter()
        with ProcessPoolExecutor(1, initializer=init, initargs=(run, h)) as pool:
            fresh = pool.submit(compute, (0, "fresh")).result()
        assert all(fresh["pid"] != restore(v, h, entries[i])[0]["pid"] for i in pilot)
        write(
            p,
            dict(
                lock=h,
                results=a,
                indices=pilot,
                pilot_wall=wall,
                fresh_process=fresh,
                rate=rate,
                fresh_wall=perf_counter() - t,
                redundant_calls=159,
                command=sys.orig_argv,
                utc=now(),
            ),
        )
    smoke = read(p)
    assert smoke["lock"] == h and smoke["indices"] == pilot
    for i, x in zip(pilot, smoke["results"], strict=True):
        check(directory(v, entries[i]) / "receipt.json", x["receipt"])
    final = out / "production.json"
    if final.exists():
        done = read(final)
        assert done["lock"] == h and done["pilot"] == sha256(p)
        for e in entries:
            check(directory(v, e) / "receipt.json", done["receipts"][e["case"]])
            restore(v, h, e)
        print("Verified completed production", len(entries), flush=True)
        return
    updates = []
    receipts = {}
    cached = 0
    t = perf_counter()
    with ProcessPoolExecutor(2, initializer=init, initargs=(run, h)) as pool:
        for i in range(0, len(entries), 10):
            jobs = [(j, "production") for j in range(i, i + 10)]
            for (j, _), result in zip(jobs, pool.map(compute, jobs), strict=True):
                receipts[entries[j]["case"]] = result["receipt"]
                cached += int(result["cached"])
            secs = perf_counter() - t
            n = len(receipts)
            updates.append(progress(run, start, n * 9, (n - cached) * 9 * 60 / secs, "production"))
            write(LOCAL / run / "completed.json", dict(lock=h, receipts=receipts), replace=True)
    assert len(receipts) == 120 and cached >= 2
    write(
        final,
        dict(
            lock=h,
            pilot=sha256(p),
            receipts=receipts,
            events=updates,
            cached_cases=cached,
            production_after_pilot_s=perf_counter() - t,
            queue_wall_s=perf_counter() - t0,
            command=sys.orig_argv,
            utc=now(),
        ),
    )
    print("Finished E11 production", flush=True)


def failure(run):
    """Record the failure under the affected run for inspection."""
    p = path(run) / "failures.json"
    events = read(p) if p.exists() else []
    events.append(dict(utc=now(), command=sys.orig_argv, traceback=traceback.format_exc()))
    write(p, events, replace=True)


if __name__ == "__main__":
    run = sys.argv[1]
    out = path(run)
    if not (out / "failures.json").exists():
        write(out / "failures.json", [])
    try:
        run_queue(run, *sys.argv[2:])
    except BaseException:
        failure(run)
        raise
