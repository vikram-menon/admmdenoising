"""E07 inference worker. No reference data or scoring code. Run from the staged folder."""

import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.weights import LUMA, _pool, _scaled_score, penalty_map, sample_scores


def utc():
    """Timestamp worker progress in UTC."""
    return datetime.now(timezone.utc).isoformat()


def digest(x):
    """Fingerprint contiguous array contents for comparison on the scoring host."""
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def rms(x):
    """Compute the root mean squared residual with double precision accumulation."""
    return float(np.sqrt(np.square(x, dtype=np.float64).mean()))


def sh(*args):
    """Run the requested system diagnostic and capture its output."""
    return subprocess.check_output(args, text=True).strip()


def sync():
    """Wait for pending device work before reading the timer."""
    dr.sync_thread()
    torch.cuda.synchronize()


def monitor():
    """Sample GPU activity and resource usage during measurement."""
    import resource

    v = sh(
        "nvidia-smi",
        "--query-gpu=memory.used,temperature.gpu,clocks.sm,pstate,power.draw",
        "--format=csv,noheader",
    )
    return dict(
        utc=utc(),
        rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_peak_bytes=torch.cuda.max_memory_allocated(),
        gpu=v,
        free_bytes=shutil.disk_usage(".").free,
    )


def setup(models):
    """Validate the CUDA environment and initialize the requested backends."""
    global torch, mi, dr, CFG, PLAN, TOL, LIB, DEV, NET, TRANSFORM
    tick = clock()
    import drjit as dr
    import mitsuba as mi
    import torch

    from admmdenoising.models.ffdnet import ColorFFDNet, HDRTransform, load_pretrained
    from admmdenoising.models.oidn import OIDN
    from admmdenoising.studies.denoiser_transfer.adapters import network

    PLAN = read_json(Path("design.json"))
    CFG = PLAN["config"]
    TOL = CFG["tolerances"]
    mi.set_variant("cuda_ad_rgb")
    assert __debug__ and mi.__version__ == "3.7.1" and dr.__version__ == "1.2.0"
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA and torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_grad_enabled(False)
    TRANSFORM = HDRTransform(0.12, 4.0)
    LIB = Path("oidn-2.3.3.x86_64.linux/lib/libOpenImageDenoise.so")
    threads = min(len(os.sched_getaffinity(0)), 8)
    sync()
    cold = dict(init_s=clock() - tick)
    NET = {}
    DEV = None
    for name in sorted(models):
        tick = clock()
        if name == "oidn":
            DEV = OIDN(LIB, threads)
            assert DEV.version == 20303
        elif name == "frozen":
            NET[name] = load_pretrained("frozen.pth", "cuda")
        elif name == "1k-spatial":
            net = ColorFFDNet()
            net.load_state_dict(
                torch.load("spatial.pt", map_location="cpu", weights_only=True), strict=True
            )
            NET[name] = net.eval().cuda()
        elif name == "drunet":
            NET[name] = network().cuda()
        elif name == "bm3d":
            import bm3d

            from admmdenoising.studies.denoiser_transfer.bm3d import color

            assert md.version("bm3d") == "3.0.9"
        elif name == "optix":
            assert Path("/usr/share/nvidia/nvoptix.bin").is_file()
        if name in NET:
            assert all(p.is_cuda and p.dtype == torch.float32 for p in NET[name].parameters())
        sync()
        cold[name] = clock() - tick
    versions = {
        k: md.version(k)
        for k in ("torch", "numpy", "scipy", "bm3d", "PyWavelets", "drjit", "mitsuba")
    }
    return dict(
        cold=cold,
        python=sys.version,
        platform=platform.platform(),
        versions=versions,
        gpu=sh(
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader",
        ),
        cpu=next(s for s in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in s),
        cpus=sorted(os.sched_getaffinity(0)),
        oidn_threads=threads,
        torch_threads=torch.get_num_threads(),
        env={
            x: os.getenv(x) for x in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        oidn=sha256(LIB),
        optix=sha256(Path("/usr/share/nvidia/nvoptix.bin")),
        cuda=torch.version.cuda,
        torch_gpu=torch.cuda.get_device_name(),
        tf32=False,
        variant=mi.variant(),
        torch_models=sorted(NET),
        memory=monitor(),
        source=sha256(Path(__file__)),
        design=sha256(Path("design.json")),
    )


def scene(pid, guides):
    """Build a permitted pilot or audit scene with optional guide channels."""
    from admmdenoising.rendering.scenes import scene_dict
    from admmdenoising.studies.pooled_variance.scenes import build

    if pid in PLAN["pilot"]:
        rec = PLAN["pilot"][pid]
        spec = scene_dict(mi, rec["layout"], 256, rec["scale"])
    else:
        rec = PLAN["recipes"][pid]
        assert rec["split"] == "audit-v2" and pid in CFG["parents"]
        for p in rec.get("parts", []):
            assert sha256(Path(p["file"])) == p["hash"]
        spec = build(mi, rec, ".")
    if not guides:
        spec["integrator"] = spec["integrator"]["beauty"]
    s = mi.load_dict(spec)
    assert list(s.sensors()[0].film().size()) == [256, 256]
    if guides:
        assert list(s.integrator().aov_names()) == [
            "beauty.R",
            "beauty.G",
            "beauty.B",
            "beauty.A",
            "albedo.R",
            "albedo.G",
            "albedo.B",
            "normal.X",
            "normal.Y",
            "normal.Z",
            "depth.T",
        ]
    return s


def camera_for(pid):
    """Look up the camera associated with the selected render recipe."""
    if pid in PLAN["pilot"]:
        return [
            [0.43 * 0.4, 1.43 + 0.32 * 0.3, -2.8],
            [0, 1.18, 2.4 if pid == "rooms-held" else 1.5],
        ]
    return PLAN["recipes"][pid]["camera"][:2]


class Stats:
    """FP64 streaming RGB/AOV means and luminance moments, using only requested statistics."""

    def __init__(self, fire, pool):
        """Allocate running statistics only for the requested weight estimators."""
        self.fire = fire
        self.pool = pool
        self.n = 0
        self.total = 0.0
        self.sum_lum = 0.0
        self.m2 = 0.0
        self.maximum = 0.0

    def add(self, a):
        """Update channel sums, peak luminance and the optional centered second moment."""
        if self.n == 0:
            self.total = a.astype(float)
        else:
            self.total += a
        self.n += 1
        if self.fire:
            lum = a[..., :3] @ LUMA
            self.maximum = np.maximum(self.maximum, lum)
            if self.pool and self.n > 1:
                # Update the centered sum of squares from the previous mean before adding this ray
                # to the luminance sum. This avoids retaining the sample stack.
                delta = lum - self.sum_lum / (self.n - 1)
                self.m2 += delta * delta * ((self.n - 1) / self.n)
            if self.n == 1:
                self.sum_lum = lum.astype(float)
            else:
                self.sum_lum += lum

    def maps(self, b):
        """Convert accumulated sample statistics to normalized solver maps."""
        if not self.fire:
            return {}
        mean = self.sum_lum / self.n
        score = self.maximum / np.maximum(self.sum_lum, 0.01 * self.n) - 1 / self.n
        out = {"firefly": _scaled_score(np.maximum(score, 0))}
        if self.pool:
            # The first divisor gives the unbiased ray variance. The
            # second converts it to variance of the pixel mean.
            var = self.m2 / (self.n - 1) / self.n
            pooled = _pool(var, b["normal"], b["depth"], b["albedo"])
            out["pooled"] = _scaled_score(np.sqrt(pooled) / np.maximum(mean, 0.01))
        return out


def unpack(a):
    """Preserve a beauty-only render or split the full auxiliary channel stack."""
    if a.shape[-1] == 3:
        return {"beauty": np.ascontiguousarray(a)}
    from admmdenoising.studies.pooled_variance.render import unpack as unpack_aov

    return unpack_aov(a)


def acquire(sc, method, draws, retain=False):
    """Collect the requested sample stream and optionally retain individual rays."""
    stack = method["mode"] == "stack"
    fire = method["model"] == "1k-spatial" or method["solver"] == "firefly"
    pool = method["solver"] == "pooled"
    assert not fire or stack
    samples = method["spp"] // len(draws)
    assert samples * len(draws) == method["spp"] and (not stack or samples == 1)
    stats = Stats(fire, pool)
    full = []
    render_s = copy_s = 0.0
    before = clock()
    size = 0
    for seed in draws:
        t = clock()
        image = mi.render(sc, seed=seed, spp=samples)
        dr.eval(image)
        dr.sync_thread()
        cut = clock()
        a = np.asarray(image, dtype=np.float32).copy()
        assert a.shape in ((256, 256, 3), (256, 256, 10))
        render_s += cut - t
        copy_s += clock() - cut
        size += a.nbytes
        if len(draws) > 1:
            stats.add(a)
        if retain:
            full.append(a)
    b = unpack((stats.total / stats.n).astype("f") if len(draws) > 1 else a)
    split = clock()
    maps = stats.maps(b)
    return (
        b,
        maps,
        dict(
            render_s=render_s,
            copy_s=copy_s,
            stats_s=split - before - render_s - copy_s,
            maps_s=clock() - split,
            render_calls=len(draws),
            render_batch=samples,
            download_bytes=size,
        ),
        full,
    )


def weights(m, maps):
    """Derive the solver penalty and noise field from the selected map."""
    from admmdenoising.models.ffdnet import spatial_sigma

    c = m["sigma_255"] / 255 if m["sigma_255"] else None
    if m["model"] == "1k-spatial":
        c = spatial_sigma(penalty_map(maps["firefly"], 1.0, 0.9), 1.0, c)
    w = None
    if m["solver"] == "scalar":
        w = np.full((256, 256), m["rho"], "f")
    elif m["solver"] in ("firefly", "pooled"):
        w = penalty_map(maps[m["solver"]], m["rho"], m["alpha"])
    return c, w


def adapter(stack, b, model, c):
    """Bind a backend to this observation and retain encoded outputs for later checks."""
    from admmdenoising.models.ffdnet import sigma_tensor

    if model == "oidn":
        return stack.enter_context(DEV.filter(b["albedo"], b["normal"])), None
    if model == "optix":
        from admmdenoising.studies.denoiser_transfer.optix import Optix

        return Optix(b), None
    outputs = []
    if model == "bm3d":
        from admmdenoising.studies.denoiser_transfer.bm3d import color

        def denoise(x):
            """Run color BM3D in the compressed domain and return linear RGB."""
            z = color(TRANSFORM.encode(torch.from_numpy(x)).numpy(), c)
            v = torch.as_tensor(z, dtype=torch.float32)
            outputs.append(v)
            return TRANSFORM.decode(v).contiguous().numpy()
    else:
        net = NET[model]
        sigma = sigma_tensor(c, "cuda")

        def denoise(x):
            """Prepare channel-first CUDA tensors and decode the model output to host RGB."""
            v = torch.from_numpy(x).cuda().permute(2, 0, 1)[None]
            z = TRANSFORM.encode(v)
            if model == "drunet":
                out = net(torch.cat((z, sigma.expand(1, 1, 256, 256)), 1))
            else:
                out = net(z, sigma)
            assert out.is_cuda and out.dtype == torch.float32
            outputs.append(out)
            return TRANSFORM.decode(out)[0].permute(1, 2, 0).contiguous().cpu().numpy()

    return denoise, outputs


def solve(y, w, m, call):
    """Run every actual call. Preserve states for untimed diagnostic reductions."""
    history = []
    x = z = y
    u = np.zeros_like(y)
    a = w[..., None] if w is not None else None
    if a is not None:
        denom = 1 + a
    for i in range(m["step"]):
        # Use the raw array for the exact first call so floating-point cancellation cannot perturb
        # comparisons with the direct baseline.
        nx = y if i == 0 else (y + a * (z - u)) / denom
        v = y if i == 0 else nx + u
        if m["solver"] == "scalar" and m["rho"] == 1:
            # E06's unit-center invariant. Keep both the computed input and the actual evaluation.
            deviation = v
            v = y
        else:
            deviation = None
        t = clock()
        nz = call(v)
        cost = clock() - t
        nu = u + (nx - nz) if w is not None else u
        history.append((x, z, u, nx, nz, nu, v, cost, deviation))
        x, z, u = nx, nz, nu
    return z, history


def diagnostics(history, w, outputs):
    """Reduce saved solver states to residuals and check the unit-penalty invariant."""
    rows = []
    for i, (x, z, u, nx, nz, nu, v, cost, check) in enumerate(history):
        assert np.isfinite(v).all() and np.isfinite(nz).all() and np.isfinite(nu).all()
        change = nz.astype(float) - z
        data = dict(
            step=i + 1,
            negative=float((v < 0).mean()),
            above_white=None,
            clipped=None,
            denoiser_s=cost,
            primal_rms=rms(nx - nz),
            dual_rms=None if w is None else rms(change * w[..., None]),
            x_change_rms=rms(nx.astype(float) - x),
            z_change_rms=rms(change),
            u_change_rms=rms(nu.astype(float) - u),
            unit_deviation=None if check is None else float(abs(check - v).max()),
        )
        if check is not None:
            assert data["unit_deviation"] <= 1e-6 * max(1.0, float(abs(v).max()))
        if outputs is not None:
            out = outputs[i].cpu().numpy()
            assert np.isfinite(out).all()
            data.update(
                above_white=float((v > 4).mean()), clipped=float(((out < 0) | (out > 1)).mean())
            )
        rows.append(data)
    return rows


def infer(b, maps, m):
    """Separate map and adapter setup from the denoiser trajectory."""
    t = clock()
    c, w = weights(m, maps)
    t1 = clock()
    if m["step"] == 0:
        return b["beauty"], [], None, None, None, 0.0, 0.0
    with ExitStack() as stack:
        call, outputs = adapter(stack, b, m["model"], c)
        t2 = clock()
        result, hist = solve(b["beauty"], w, m, call)
    return result, hist, outputs, c, w, t1 - t, t2 - t1


def measure(sc, cam, m, draws):
    """Time one complete rendering and denoising operation before computing diagnostics."""
    sync()
    start = clock()
    b, maps, timing, _ = acquire(sc, m, draws)
    b["camera"] = cam
    out, hist, encoded, c, w, weight_s, setup_s = infer(b, maps, m)
    out = np.ascontiguousarray(out)
    sync()
    elapsed = clock() - start
    assert out.shape == (256, 256, 3) and out.dtype == np.float32 and np.isfinite(out).all()
    assert len(hist) == m["step"]
    if w is not None:
        assert w.min() > 0 and abs(w.mean(dtype=float) - m["rho"]) <= TOL["weight_mean_abs"]
    traces = diagnostics(hist, w, encoded)
    y = b["beauty"]
    first = hist[0][4] if hist else out
    assert not hist or hist[0][6] is y
    denoise = sum(v["denoiser_s"] for v in traces)
    other = (
        elapsed
        - sum(timing[k] for k in ("render_s", "copy_s", "stats_s", "maps_s"))
        - weight_s
        - setup_s
        - denoise
    )
    info = dict(
        **timing,
        total_s=elapsed,
        weight_s=weight_s,
        setup_s=setup_s,
        denoiser_s=denoise,
        solver_sync_s=other,
        calls=len(hist),
        input_sha256=digest(y),
        prediction_sha256=digest(out),
        first_sha256=digest(first),
        c_sha256=digest(c) if isinstance(c, np.ndarray) else None,
        w_sha256=digest(w) if w is not None else None,
        w_mean=float(w.mean(dtype=float)) if w is not None else None,
        guide_sha256=digest(np.dstack([b[k] for k in ("normal", "albedo", "depth")]))
        if "normal" in b
        else None,
    )
    return info, dict(y=y, z=out, first=first), traces


def save(name, data, images):
    """Stage measurement metadata and retained arrays in a single compressed bundle."""
    p = Path(name + ".npz")
    temp = Path(name + ".pending.npz")
    meta = json.dumps(data, allow_nan=False, separators=(",", ":"))
    np.savez_compressed(temp, record=np.frombuffer(meta.encode(), dtype=np.uint8), **images)
    temp.replace(p)
    item = dict(file=p.name, bytes=p.stat().st_size, sha256=sha256(p), utc=utc(), memory=monitor())
    write_json(Path(name + ".receipt.json"), item)
    print("E07_DONE", json.dumps(item), flush=True)


def progress(**kwargs):
    """Publish a timestamped status record for the local controller."""
    write_json(Path("progress.json"), dict(utc=utc(), **kwargs))


def pilot():
    """Check device parity and gather costs before freezing the full workload."""
    hw = setup({m["model"] for m in read_json(Path("design.json"))["methods"].values()})
    data = {"hardware": hw, "adapter": {}, "historical": {}, "volume": {}, "utc": utc()}
    images = {}
    with np.load("fixture.npz", allow_pickle=False) as inp:
        bundle = {k: inp[k] for k in ("beauty", "normal", "depth", "albedo", "samples")}
        bundle["camera"] = inp["camera"].tolist()
        scores = sample_scores(
            bundle["samples"], bundle["normal"], bundle["depth"], bundle["albedo"], 0.01
        )
        for k, m in PLAN["methods"].items():
            if m["solver"] != "single" or m["spp"] != 8:
                continue
            name = m["model"]
            progress(adapter=name)
            z, hist, *_ = infer(bundle, scores, m)
            z2 = infer(bundle, scores, m)[0]
            ref = inp["expected_" + name]
            diff = rms(z.astype(float) - ref)
            rerun = rms(z.astype(float) - z2)
            data["adapter"][name] = dict(
                rms=diff,
                max_abs=float(abs(z - ref).max()),
                repeat_rms=rerun,
                expected=digest(ref),
                actual=digest(z),
                cold_call_s=hist[0][7],
                ok=bool(diff <= TOL["direct_rms"][name] and rerun <= TOL["repeat_rms"]),
            )
            print(name, data["adapter"][name], flush=True)
    native_seed = CFG["pilot_seed_base"]
    for pid, h in PLAN["pilot"].items():
        scenes = {flag: scene(pid, flag) for flag in (True, False)}
        pilot_data = data["historical"][pid] = {}
        for spp in (8, 32):
            progress(pilot=pid, spp=spp)
            draws = h["samples"][str(spp)]["seeds"]
            m = PLAN["methods"][f"matched/1k-spatial/k8/pooled@{spp}"]
            b, maps, _, full = acquire(scenes[True], m, draws, True)
            y = b["beauty"]
            y0 = acquire(scenes[False], m | {"solver": "scalar"}, draws)[0]["beauty"]
            full = np.stack(full)
            assert np.array_equal(y, full[..., :3].mean(axis=0, dtype=float).astype("f"))
            scores = sample_scores(full[..., :3], b["normal"], b["depth"], b["albedo"], 0.01)
            errors = {
                k: float(np.abs(maps[k] - scores[old]).max())
                for k, old in (("firefly", "firefly"), ("pooled", "pooled-relative"))
            }
            cw = weights(m, maps)
            refcw = weights(m, {"firefly": scores["firefly"], "pooled": scores["pooled-relative"]})
            errors.update(
                C=float(abs(cw[0] - refcw[0]).max()), W=float(abs(cw[1] - refcw[1]).max())
            )
            tag = f"{pid}-{spp}"
            images.update({tag + "-" + k: b[k] for k in ("beauty", "albedo", "normal", "depth")})
            item = pilot_data[str(spp)] = dict(
                errors=errors,
                sample_hash=digest(full[..., :3]),
                plain_rms=rms(y0.astype(float) - y),
                identical=bool(np.array_equal(y, y0)),
                first={},
                cost={},
            )
            first = {}
            for k, method in PLAN["methods"].items():
                if method["spp"] != spp:
                    continue
                native = method["mode"] == "native"
                ids = [native_seed] if native else draws
                timing, values, steps = measure(
                    scenes[method["guides"]], camera_for(pid), method, ids
                )
                item["cost"][k] = timing
                if method["step"] > 1:
                    name = method["model"]
                    if name not in first:
                        direct = PLAN["methods"][f"{name}/single@{spp}"]
                        b["camera"] = camera_for(pid)
                        first[name] = (
                            infer(b, maps, direct)[0]
                            if not native
                            else infer(
                                acquire(scenes[True], method, ids)[0] | {"camera": camera_for(pid)},
                                {},
                                direct,
                            )[0]
                        )
                    item["first"][k] = rms(values["first"].astype(float) - first[name])
            native_seed += 1
            print(tag, item["errors"], item["plain_rms"], item["first"], flush=True)
        for spp in (64, 128, 256):
            ids = list(range(native_seed, native_seed + spp // 64))
            native_seed += len(ids)
            m = PLAN["methods"][f"raw@{spp}"]
            pilot_data[str(spp)] = dict(
                cost={f"raw@{spp}": measure(scenes[False], camera_for(pid), m, ids)[0]}
            )
        del scenes
    pid = "media-haze"
    # Cost only. Use disjoint pilot draws. No audit reference or scores on the worker.
    vol = {flag: scene(pid, flag) for flag in (True, False)}
    for key in (
        "raw@8",
        "raw@32",
        "raw@64",
        "optix/single@32",
        "matched/frozen/k8/firefly@8",
        "matched/frozen/k8/firefly@32",
        "matched/1k-spatial/k8/pooled@32",
    ):
        progress(volume=key)
        m = PLAN["methods"][key]
        count = m["spp"] if m["mode"] == "stack" else 1
        ids = list(range(native_seed, native_seed + count))
        native_seed += count
        data["volume"][key] = dict(
            draws=ids, timing=measure(vol[m["guides"]], camera_for(pid), m, ids)[0]
        )
        print(key, data["volume"][key]["timing"]["total_s"], flush=True)
    data.update(finished=utc(), pilot_native_end=native_seed, memory=monitor())
    save("pilot", data, images)


if __name__ == "__main__" and sys.argv[1] == "pilot":
    pilot()


def benchmark(block, lock, hw):
    """Measure a complete scheduled block with the locked hardware settings."""
    pid = block["parent"]
    name = block["id"]
    begin = utc()
    tick = clock()
    methods = {k: PLAN["methods"][k] for k, _, _ in block["jobs"]}

    def guided(m):
        """Decide whether this acquisition must render auxiliary channels."""
        return m["guides"] or m["model"] in lock["use_aov_for_model"]

    scenes = {g: scene(pid, g) for g in sorted(set(map(guided, methods.values())))}
    camera = camera_for(pid)
    sync()
    scene_cold = clock() - tick
    warm = []
    images = {}
    records = []

    def bench(k, r):
        """Measure the scheduled method and repetition within the allowed time window."""
        if time.time() >= lock["work_end_epoch"]:
            raise TimeoutError("Stop for E07 closeout")
        m = methods[k]
        draws = lock["seeds"][pid][str(m["spp"]) + "-" + str(r)][m["mode"]]
        return measure(scenes[guided(m)], camera, m, draws)

    for k in methods:
        progress(block=name, warming=k)
        for j in range(3):
            info, _, _ = bench(k, j + 1)
            warm.append(
                dict(key=k, render_repeat=j + 1, seconds=info["total_s"], calls=info["calls"])
            )
    pre = monitor()
    started = utc()
    seen = {}
    for order, (key, r, rep) in enumerate(block["jobs"]):
        if order % 4 == 0:
            progress(block=name, measuring=order, total=len(block["jobs"]), key=key)
        info, values, trace = bench(key, r)
        m = methods[key]
        record = dict(key=key, render_repeat=r, rep=rep, order=order, trace=trace, **info)
        if rep == 1:
            for field, array in values.items():
                h = digest(array)
                if h not in images:
                    images[h] = array.copy()
            seen[key, r] = record
        prev = seen[key, r]
        assert info["input_sha256"] == prev["input_sha256"]
        for field in ("w_sha256", "c_sha256", "guide_sha256"):
            assert info[field] == prev[field]
        for target, field in (("z", "prediction_sha256"), ("first", "first_sha256")):
            delta = rms(values[target].astype(float) - images[prev[field]])
            record[target + "_repeat_rms"] = delta
            if delta > TOL["repeat_rms"]:
                raise ArithmeticError(
                    f"Unstable timed replay {key} seed {r} repeat {rep} RMS {delta}"
                )
        if m["solver"] == "scalar" and m["rho"] == 1:
            assert rms(values["first"].astype(float) - values["z"]) < 1e-6
        records.append(record)
    post = monitor()
    # Explicit pairing checks, independent of stored array names.
    for (key, r), row in seen.items():
        m = methods[key]
        if m["solver"] in ("pooled", "firefly"):
            ref = seen[f"matched/{m['model']}/k8/scalar@{m['spp']}", r]
            assert row["input_sha256"] == ref["input_sha256"]
            assert row["c_sha256"] == ref["c_sha256"]
            assert (
                rms(images[row["first_sha256"]].astype(float) - images[ref["first_sha256"]])
                <= TOL["first_rms"]
            )
    data = dict(
        name=name,
        parent=pid,
        hardware=hw,
        lock=sha256(Path("execution-plan.json")),
        begin=begin,
        scene_cold_s=scene_cold,
        warmups=warm,
        pre=pre,
        started=started,
        post=post,
        records=records,
        duration=clock() - tick,
    )
    save(name, data, images)


def batch():
    """Dispatch the assigned blocks on the initialized worker."""
    params = read_json(Path("job.json"))
    lock = read_json(Path("execution-plan.json"))
    assert sha256(Path("execution-plan.json")) == params["sha256"]
    design = read_json(Path("design.json"))
    todo = [b for b in design["blocks"] if b["id"] in params["blocks"]]
    assert len(todo) == len(params["blocks"])
    models = {design["methods"][k]["model"] for b in todo for k, r, rep in b["jobs"]}
    hw = setup(models)
    assert hw["source"] == lock["worker_sha256"]
    for k in (
        "gpu",
        "versions",
        "variant",
        "tf32",
        "oidn_threads",
        "torch_threads",
        "oidn",
        "optix",
        "design",
        "cpu",
    ):
        assert hw[k] == lock["hardware"][k], k
    for block in todo:
        name = block["id"]
        if Path(name + ".receipt.json").exists():
            require = read_json(Path(name + ".receipt.json"))
            assert sha256(Path(name + ".npz")) == require["sha256"]
            continue
        progress(block=name, loading=True)
        benchmark(block, lock, hw)
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    progress(done=True)


if __name__ == "__main__" and sys.argv[1] == "batch":
    batch()
