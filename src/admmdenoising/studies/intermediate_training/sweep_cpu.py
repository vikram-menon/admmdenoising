"""Isolated E09 CPU continuation. Stage one entire center at a time, scoring as we go."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation

from .data import (
    check,
    digest,
    immutable,
    load,
    read_json,
    sha256,
    targets,
    verify,
    write_json,
)
from .eval import ARMS, PAIRS, model_pair, predict, score, verified_pair
from .sweep_design import CENTERS, OUT, PLAN, REFS, REPORT, SOLVERS, WORK, budget, clock, original
from .sweep_preflight import archived, settings


def stage():
    """Bind the CPU sweep to the verified preflight and development case list."""
    pre = read_json(OUT / "preflight.json")
    verify(OUT / "run.json", pre["run"])
    run = read_json(OUT / "run.json")
    for p, h in {**run["original"], **run["sources"]}.items():
        verify(Path(p), h)
    lock = OUT / "inference.json"
    policy = dict(
        run=pre["run"],
        preflight=sha256(OUT / "preflight.json"),
        cpu=sha256(Path(__file__)),
        first="Exact verified E09 direct output; use historical step 1 time and clipping.",
        tolerance=read_json(original("run.json"))["config"]["scalar_tolerance"],
        pilot="First parent at 8 spp and fifth at 32 spp, repeat 1. Raw 62026 and mixed 62028.",
    )
    if not lock.exists():
        immutable(lock, dict(policy=policy, command=sys.orig_argv, **budget()))
    check(read_json(lock)["policy"] == policy, "Inference plan changed")
    return sha256(lock), run["entries"]


def init(lock):
    """Load the locked run once per worker process."""
    global LOCK, LEDGERS, RUN, ASSETS
    settings()
    verify(OUT / "inference.json", lock)
    LOCK = lock
    RUN = read_json(OUT / "run.json")
    ASSETS = read_json(OUT / "preflight.json")["cases"]
    LEDGERS = {tag: read_json(original(tag + ".json")) for tag in PAIRS}


@lru_cache(maxsize=6)
def models(tag):
    """Restore the two conditioning arms for a training tag."""
    obj, info = verified_pair(tag)
    check(info["sha256"] == LEDGERS[tag]["checkpoint"], tag)
    return model_pair(obj)


def directory(e, tag, rho, shuffled):
    """Separate shuffled controls from the main sweep on disk."""
    stage_id = "shuffle" if shuffled else "sweep"
    return WORK / stage_id / str(rho) / e["case"] / tag


def options(shuffled):
    """List solver and permutation choices for this stage."""
    if shuffled:
        return [("fire-shuffled", seed) for seed in PLAN["shuffle_seeds"]]
    return [(s, None) for s in SOLVERS]


def build_maps(bundle, rho, shuffled):
    """Construct penalty maps and retain their preparation costs and identities."""
    m = Maps(bundle, need_pool=not shuffled)
    weights = {}
    info = {}
    donor = m.weight("firefly", rho, 0.9) if shuffled else None
    for solver, seed in options(shuffled):
        start = perf_counter()
        w = m.weight(solver, rho, 0 if solver == "scalar" else 0.9, seed)
        construct = perf_counter() - start
        mean = float(w.mean(dtype=float))
        check(
            w.shape == (256, 256)
            and w.min() > 0
            and np.isfinite(w).all()
            and abs(mean - rho) < 1e-6,
            solver,
        )
        if shuffled:
            check(np.array_equal(np.sort(w, axis=None), np.sort(donor, axis=None)), "W histogram")
        name = solver if seed is None else solver + "-" + str(seed)
        weights[name] = w
        info[name] = dict(
            solver=solver,
            shuffle_seed=seed,
            rho=rho,
            alpha_W=0 if solver == "scalar" else 0.9,
            w_build_s=construct,
            w_sha256=digest(w),
            w_mean=mean,
            w_min=float(w.min()),
            w_max=float(w.max()),
            histogram_sha256=digest(np.sort(w, axis=None)),
            donor_sha256=digest(donor) if shuffled else None,
        )
    return m, weights, info


def infer(y, nets, firsts, maps, shuffled):
    """Only the original low-spp input, verified direct calls, networks and low-spp maps enter."""
    m, weights, meta = maps
    raw = digest(y)
    images, records = {}, {}
    for a in ["spatial"] if shuffled else ARMS:
        net = nets[a]
        c, cost = m.conditioning(a, 15)
        pattern = np.full((256, 256), c, dtype="f") if a == "uniform" else c
        ch = digest(pattern)
        direct, first, c0, y0 = firsts[a]
        check(ch == c0 and raw == y0 and c is not None, "C or noisy input mismatch")
        start = perf_counter()
        enc = []

        def hook(module, args, output):
            """Save the encoded prediction before the HDR inverse transform."""
            enc[:] = [output.detach().numpy()]

        with ExitStack() as stack, np.errstate(over="raise", invalid="raise", divide="raise"):
            stack.callback(net.register_forward_hook(hook).remove)
            denoise = FFDNetDenoiser(net, HDRTransform(0.12, 4.0), c)
            setup = perf_counter() - start
            check(denoise.device.type == "cpu", "No GPU")
            for name, w in weights.items():
                ((_, z, trace),) = continuation(y, direct, first, w, [8], denoise, enc)
                check(
                    z.dtype == np.float32
                    and z.shape == y.shape
                    and np.isfinite(z).all()
                    and z.min() >= 0
                    and z.max() <= 4.00001
                    and len(trace) == 8,
                    name,
                )
                change = float(np.sqrt(np.mean((z.astype(float) - direct) ** 2)))
                if name == "scalar":
                    check(trace[1]["z_change_rms"] > 0 and change > 0, "Trivial scalar trajectory")
                check(
                    raw == digest(y)
                    and digest(pattern) == ch
                    and digest(w) == meta[name]["w_sha256"]
                    and digest(np.broadcast_to(denoise.sigma.numpy().squeeze(), (256, 256))) == ch,
                    "Mutation",
                )
                k = a + "-" + name
                images[k] = z
                fees = m.charges(meta[name]["solver"], a)
                map_s = cost + sum(fees.values()) + meta[name]["w_build_s"]
                solver_s = trace[-1]["solver_seconds"]
                records[k] = dict(
                    **meta[name],
                    **fees,
                    c_sha256=ch,
                    input_digest=raw,
                    step=8,
                    sigma_255=15,
                    conditioning=a,
                    alpha_C=0.9 if a == "spatial" else 0,
                    map_s=map_s,
                    setup_s=setup,
                    conditioning_s=cost,
                    solver_s=solver_s,
                    denoiser_s=sum(r["denoiser_seconds"] for r in trace),
                    total_s=solver_s + map_s + setup,
                    direct_sha256=digest(direct),
                    direct_rms_difference=change,
                    prediction_sha256=digest(z),
                    output_min=float(z.min()),
                    output_max=float(z.max()),
                    over_white=int((z.max(-1) > 4).sum()),
                    trace=trace,
                )
    return images, records


def read_job(e, tag, rho, shuffled, lock, pixels=True):
    """Check saved case inputs, model identity and optionally prediction pixels."""
    d = directory(e, tag, rho, shuffled)
    receipt = read_json(d / "receipt.json")
    verify(d / "record.json", receipt["record"])
    rec = read_json(d / "record.json")
    check(
        rec["plan"] == lock
        and rec["entry"] == e
        and rec["tag"] == tag
        and rec["rho"] == rho
        and rec["shuffled"] == shuffled,
        d,
    )
    keys = {
        a + "-" + (s if seed is None else f"{s}-{seed}")
        for a in (["spatial"] if shuffled else ARMS)
        for s, seed in options(shuffled)
    }
    check(
        set(rec["meta"]) == keys
        and len(rec["scores"]) == 3 * len(keys)
        and {(r["key"], r["reference"]) for r in rec["scores"]} == set(product(keys, REFS)),
        d,
    )
    z = {}
    if pixels:
        verify(d / "linear.npz", rec["archive_sha256"])
        with np.load(d / "linear.npz", allow_pickle=False) as f:
            check(set(f.files) == keys, d)
            for k in keys:
                x = f[k]
                check(
                    x.dtype == np.float32
                    and x.shape == (256, 256, 3)
                    and np.isfinite(x).all()
                    and digest(x) == rec["meta"][k]["prediction_sha256"],
                    d,
                )
                z[k] = x
    return receipt, rec, z


def compute(args):
    """Resume a verified case or compute and score both conditioning arms."""
    index, tag, rho, shuffled, replay = args
    e = RUN["entries"][index]
    case = e["case"]
    d = directory(e, tag, rho, shuffled)
    if (d / "receipt.json").exists():
        return read_job(e, tag, rho, shuffled, LOCK)[0]
    budget()
    check(rho in CENTERS and (not shuffled or tag.startswith("mixed-")), args)
    cpu, start = time.process_time(), perf_counter()
    nets = models(tag)
    bundle = load(e, "dev-v2")
    rec, old = archived(tag, e, LEDGERS)
    firsts = {}
    cases = {}
    if replay:
        exact, _, _ = predict(bundle, nets)
        for k in old:
            delta = exact[k].astype(float) - old[k]
            err = dict(
                rgb_max=float(np.abs(delta).max()), rgb_rms=float(np.sqrt(np.mean(delta * delta)))
            )
            tol = read_json(OUT / "inference.json")["policy"]["tolerance"]
            check(all(err[n] <= tol[n] for n in err), (case, tag, k, err))
            cases[k] = err
    for a in ARMS:
        k = a + "-single"
        m = rec["predictions"][k]
        firsts[a] = old[k], m["trace"][0], m["c_sha256"], m["input_digest"]
    t = perf_counter()
    y = bundle["beauty"]
    maps = build_maps(bundle, rho, shuffled)
    images, metadata = infer(y, nets, firsts, maps, shuffled)
    predict_s = perf_counter() - t
    refs = targets(e, "dev-v2")
    h = {r: digest(v) for r, v in refs.items()}
    check(ASSETS[case] == dict(raw=digest(y), references=h) and rec["target_sha256"] == h, case)
    scores, score_s = score(images, y, refs)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "linear.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as saved:
            check(
                set(saved.files) == set(images)
                and all(np.array_equal(saved[k], z) for k, z in images.items()),
                p,
            )
    else:
        tmp = d / "linear.pending.npz"
        np.savez(tmp, **images)
        tmp.replace(p)
    value = dict(
        plan=LOCK,
        entry=e,
        tag=tag,
        checkpoint=LEDGERS[tag]["checkpoint"],
        rho=rho,
        shuffled=shuffled,
        archive_sha256=sha256(p),
        target_sha256=h,
        meta=metadata,
        scores=scores,
    )
    rh = immutable(d / "record.json", value)
    immutable(
        d / "receipt.json",
        dict(
            record=rh,
            predict_s=predict_s,
            score_s=score_s,
            replay=cases,
            size=p.stat().st_size + (d / "record.json").stat().st_size,
            elapsed_s=perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            rss=psutil.Process().memory_info().rss,
            **{k: clock()[k] for k in ("utc",)},
        ),
    )
    receipt, restored, pix = read_job(e, tag, rho, shuffled, LOCK)
    check(value == restored and all(np.array_equal(pix[k], z) for k, z in images.items()), d)
    return receipt


def tasks(rho, shuffled=False):
    """Enumerate all development case and fit jobs for this penalty."""
    return [
        (i, t, rho, shuffled, False)
        for i in range(60)
        for t in PAIRS
        if not shuffled or t.startswith("mixed-")
    ]


def pilot(pool, lock, dev):
    """Check scalar and spatial predictions before launching complete blocks."""
    jobs = [
        (i, tag, rho, False, rho == CENTERS[0])
        for rho in CENTERS
        for i, tag in [(0, PAIRS[0]), (27, PAIRS[-1])]
    ]
    receipts = []
    for j in range(0, len(jobs), 2):
        start = perf_counter()
        pair = list(pool.map(compute, jobs[j : j + 2]))
        seconds = perf_counter() - start
        receipts.extend(pair)
        print("Pilot", CENTERS[j // 2], seconds, [r["predict_s"] for r in pair], flush=True)
    check(receipts == list(pool.map(compute, jobs)), "Resume mismatch")
    check(sum(len(r["replay"]) for r in receipts) == 12, "Missing historical replays")
    diffs = {}
    for i, tag, rho, _, _ in jobs:
        rec = read_job(dev[i], tag, rho, False, lock)[1]
        for k, m in rec["meta"].items():
            if m["solver"] == "scalar":
                diffs[f"{dev[i]['case']}/{tag}/{rho}/{k}"] = m["direct_rms_difference"]
    check(len(diffs) == 12 and min(diffs.values()) > 5e-6, "Pilot scalar update")
    # Exclude the first pair of jobs from the steady-state estimate so startup costs are not
    # charged on every observation.
    rate = np.mean([r["elapsed_s"] for r in receipts[2:]]) / PLAN["windows_workers"]
    stats = dict(
        projected_s=rate * 1080,
        with_margin_s=rate * 1080 * 1.18,
        shuffle_s=rate * 180,
        score_s_per_job=np.mean([r["score_s"] for r in receipts]),
        predict_s_per_job=np.mean([r["predict_s"] for r in receipts]),
        projected_bytes=int(np.mean([r["size"] for r in receipts]) * 1080),
    )
    print("Projections", stats, budget(), flush=True)
    immutable(
        OUT / "pilot.json",
        dict(
            jobs=jobs,
            receipts=receipts,
            scalar_rms=diffs,
            exact_resume=True,
            plan=lock,
            **stats,
            **budget(),
        ),
    )


def run_block(pool, lock, dev, rho, shuffled=False):
    """Finish all fits and observations at one penalty before accepting the block."""
    jobs = tasks(rho, shuffled)
    key = "shuffle" if shuffled else str(rho)
    path = OUT / (key + "-block.json")
    start = perf_counter()
    receipts, times = {}, []
    if path.exists():
        previous = read_json(path)
        check(previous["plan"] == lock, path)
        for i, tag, r, s, _ in jobs:
            verify(
                directory(dev[i], tag, r, s) / "receipt.json",
                previous["receipts"][dev[i]["case"] + "/" + tag],
            )
        return previous
    for i in range(0, len(jobs), 12):
        b = budget()
        for job, row in zip(jobs[i : i + 12], pool.map(compute, jobs[i : i + 12]), strict=True):
            j, tag, r, s, _ = job
            receipts[dev[j]["case"] + "/" + tag] = sha256(
                directory(dev[j], tag, r, s) / "receipt.json"
            )
            times.append(row)
        elapsed = perf_counter() - start
        data = dict(
            block=key,
            jobs=len(receipts),
            total=len(jobs),
            elapsed=elapsed,
            eta_s=elapsed * (len(jobs) / len(receipts) - 1),
            **clock(),
        )
        print(data, flush=True)
        write_json(WORK / (key + "-progress.json"), data)
    totals = {
        k: sum(r[k] for r in times) for k in ("score_s", "cpu_s", "elapsed_s", "predict_s", "size")
    }
    block = dict(
        plan=lock,
        rho=rho,
        shuffled=shuffled,
        command=sys.orig_argv,
        receipts=receipts,
        maximum_worker_rss=max(r["rss"] for r in times),
        totals=totals,
        block_wall_s=perf_counter() - start,
        **clock(),
    )
    immutable(path, block)
    return block


def main(action):
    """Run the requested CPU stage under the verified development plan."""
    lock, dev = stage()
    budget()
    with ProcessPoolExecutor(PLAN["windows_workers"], initializer=init, initargs=(lock,)) as pool:
        if action == "pilot":
            pilot(pool, lock, dev)
            return
        p = read_json(OUT / "pilot.json")
        check(p["plan"] == lock and p["exact_resume"], "Pilot not verified")
        if action == "shuffle":
            decision = read_json(OUT / "shuffle-decision.json")
            check(decision["allow"] and decision["plan"] == lock, "Shuffle gate")
            run_block(pool, lock, dev, decision["rho"], True)
            return
        check(action == "sweep", action)
        forecast = p["with_margin_s"] / 3
        for rho in CENTERS:
            b = budget()
            if (
                forecast + 240 > b["before_reserve_s"]
                or b["free_bytes"] < p["projected_bytes"] / 3 + 3e9
            ):
                print("Whole-block deferral", rho, forecast, b, flush=True)
                break
            block = run_block(pool, lock, dev, rho)
            forecast = max(block["block_wall_s"], block["totals"]["elapsed_s"] / 2) * 1.12


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except BaseException:
        import traceback

        write_json(
            WORK / f"exception-{time.time_ns()}.json",
            dict(command=sys.orig_argv, traceback=traceback.format_exc(), **clock()),
        )
        raise
