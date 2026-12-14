"""Fresh LLVM renders and synchronized CPU inference. No quality targets here."""

import csv
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as ns

import numpy as np
import psutil

from admmdenoising.core.weights import penalty_map
from admmdenoising.models.oidn import OIDN
from admmdenoising.rendering.scenes import scene_dict
from admmdenoising.studies.denoiser_transfer.adapters import RGBFilter
from admmdenoising.studies.pooled_variance.scenes import build

from . import worker as original
from .cpu_plan import (
    ART,
    COMPONENTS,
    ENV,
    FFD,
    GUIDES,
    LLVM,
    LLVM_SHA,
    OIDN_LIB,
    OUT,
    PARENTS,
    ROOT,
    TOL,
    C,
    clock_state,
    digest,
    load_original,
    now,
    require,
    write_json,
)


def elapsed(start):
    """Convert the monotonic nanosecond interval to seconds."""
    return (ns() - start) / 1e9


def memory():
    """Sample resident and related process memory counters."""
    stat = psutil.Process().memory_info()
    return dict(
        rss_bytes=stat.rss,
        peak_bytes=getattr(stat, "peak_wset", stat.rss),
        available_bytes=psutil.virtual_memory().available,
    )


def process_sample():
    # Command lines are checked only for the E09 marker. Do not save unrelated arguments.
    """Read competing CPU times and identify concurrent training workers."""
    cpu = {}
    e09 = []
    for p in psutil.process_iter():
        try:
            pid = p.pid
            if pid in (0, os.getpid()):
                continue
            name = p.name().lower()
            if "python" in name and any("e09s" in part.lower() for part in p.cmdline()):
                e09.append(pid)
            t = p.cpu_times()
            cpu[pid] = t.user + t.system
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return cpu, e09


def e09_active():
    # The full pre-block check includes per-process load. Within a block we only
    # need to identify new Python workers in addition to the CPU time counters.
    """Detect a newly started supplementary worker between timed rounds."""
    listing = subprocess.check_output(
        ["tasklist.exe", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
        text=True,
        errors="replace",
    )
    for row in csv.reader(listing.splitlines()):
        if len(row) < 2 or not row[1].isdigit() or int(row[1]) == os.getpid():
            continue
        try:
            if any("e09s" in arg.lower() for arg in psutil.Process(int(row[1])).cmdline()):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


class Competition(RuntimeError):
    """Signal an interrupted timing block due to competing CPU work."""
    pass


def quiet(seconds=3):
    """Measure background utilization over a fixed observation window."""
    proc, e09 = process_sample()
    if len(proc) < 15:
        raise RuntimeError("Workstation-wide process visibility required before timing")
    start = ns()
    utilization = psutil.cpu_percent(interval=seconds)
    after, current = process_sample()
    dt = elapsed(start)
    other = max((max(0, t - proc[k]) / dt for k, t in after.items() if k in proc), default=0)
    return dict(
        utc=now(),
        system_percent=utilization,
        processes=len(proc),
        busiest_other_cores=other,
        e09_pids=sorted(set(e09 + current)),
        clear=not (e09 or current) and utilization < 12.5 and other < 0.85,
    )


def quiet_gate(status, seconds=3):
    """Wait for a quiet interval without consuming the reserved analysis time."""
    while True:
        st = clock_state()
        if st["stop_measurements_remaining_s"] <= 30:
            raise TimeoutError("Protected closeout")
        q = quiet(seconds)
        with (ART / "load-checks.jsonl").open("a", encoding="utf8") as f:
            import json

            print(json.dumps(dict(status=status, **q)), file=f)
        if q["clear"]:
            return q
        print("Holding for CPU", status, q, flush=True)
        time.sleep(min(30, max(1, st["stop_measurements_remaining_s"] - 30)))


def cpu_tick():
    """Sample elapsed, process and machine CPU clocks together."""
    s = psutil.cpu_times()
    return time.perf_counter(), time.process_time(), s.user + s.system


def cpu_usage(start):
    """Estimate concurrent CPU demand by subtracting this process's work."""
    t, own, all_cpu = cpu_tick()
    dt = t - start[0]
    cores = (own - start[1]) / dt
    return dict(
        wall_s=dt,
        process_cores=cores,
        system_cores=(all_cpu - start[2]) / dt,
        external_cores=max(0.0, (all_cpu - start[2]) / dt - cores),
    )


def setup_env():
    """Apply the registered threading settings before backend initialization."""
    for k, v in ENV.items():
        os.environ[k] = v
    require(LLVM, LLVM_SHA)
    os.environ["DRJIT_LIBLLVM_PATH"] = str(LLVM.resolve())
    os.environ["TMP"] = os.environ["TEMP"] = str(LLVM.parent.resolve())


class Machine:
    """Own the CPU renderer, models and synchronization needed for matched timing."""

    def __init__(self):
        """Check the LLVM backend and prepare the local denoisers and render recipes."""
        setup_env()
        t = ns()
        import drjit as dr
        import mitsuba as mi
        import torch

        from admmdenoising.models.ffdnet import HDRTransform, load_pretrained, sigma_tensor

        torch.set_num_threads(C["threads"])
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        torch.use_deterministic_algorithms(True)
        dr.set_thread_count(C["threads"])
        mi.set_variant(C["variant"])
        assert dr.backend_v(mi.Float) == dr.JitBackend.LLVM and mi.variant() == "llvm_ad_rgb"
        assert dr.detail.llvm_version() == (20, 1, 2)
        assert torch.version.cuda is None and torch.version.hip is None
        assert torch.get_num_threads() == dr.thread_count() == 8
        self.torch = torch
        self.mi = mi
        self.dr = dr
        self.sigma_tensor = sigma_tensor
        self.hdr = HDRTransform(0.12, 4.0)
        self.design = load_original()[1]
        self.cold = dict(import_s=elapsed(t))
        t = ns()
        self.net = load_pretrained(FFD, "cpu").to(memory_format=torch.channels_last)
        assert all(
            p.device.type == "cpu" and p.dtype == torch.float32 for p in self.net.parameters()
        )
        self.cold["ffdnet_load_s"] = elapsed(t)
        t = ns()
        self.dev = OIDN(OIDN_LIB, C["threads"])
        self.cold["oidn_load_s"] = elapsed(t)
        threads = self.dev.GetDeviceInt(self.dev.device, b"numThreads")
        self.dev.check()
        assert self.dev.version == 20303 and threads == 8
        assert mi.__version__ == "3.7.1" and dr.__version__ == "1.2.0"
        self.properties = dict(
            variant=mi.variant(),
            backend=str(dr.backend_v(mi.Float)),
            llvm=dr.detail.llvm_version(),
            llvm_sha256=LLVM_SHA,
            drjit=dr.__version__,
            mitsuba=mi.__version__,
            drjit_threads=dr.thread_count(),
            torch=torch.__version__,
            torch_threads=torch.get_num_threads(),
            torch_interop=torch.get_num_interop_threads(),
            torch_mkldnn=torch.backends.mkldnn.enabled,
            torch_device=str(next(self.net.parameters()).device),
            torch_dtype=str(next(self.net.parameters()).dtype),
            torch_cuda_build=torch.version.cuda,
            torch_hip_build=torch.version.hip,
            oidn_version=self.dev.version,
            oidn_device="OIDN_DEVICE_TYPE_CPU=1",
            oidn_threads=threads,
            oidn_library=str(OIDN_LIB),
            environment=ENV,
            python=sys.version,
            numpy=np.__version__,
            cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            logical=psutil.cpu_count(),
            physical=psutil.cpu_count(False),
            ram=psutil.virtual_memory().total,
            affinity=psutil.Process().cpu_affinity(),
            cold=self.cold,
            utc=now(),
            **memory(),
        )

    def close(self):
        """Synchronize queued work and release native resources."""
        self.dr.sync_thread()
        self.dev.__exit__()

    def hardware(self):
        """Record processor and backend details for the timing report."""
        import winreg

        from threadpoolctl import threadpool_info

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as reg:
            model = winreg.QueryValueEx(reg, "ProcessorNameString")[0]
        scheme = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
        return dict(
            self.properties,
            cpu=model,
            power=scheme,
            platform=platform.platform(),
            pools=[
                {
                    k: s.get(k)
                    for k in ("internal_api", "version", "num_threads", "threading_layer", "prefix")
                }
                for s in threadpool_info()
            ],
        )

    def scene(self, pid, guides):
        """Construct an approved audit scene with the requested guide channels."""
        mi = self.mi
        if pid in C["historical"]:
            h = self.design["pilot"][pid]
            spec = scene_dict(mi, h["layout"], 256, h["scale"])
        else:
            assert pid in PARENTS
            r = self.design["recipes"][pid]
            assert r["split"] == "audit-v2" and r["id"] == pid and r["resolution"] == 256
            spec = build(mi, r, ROOT / "assets")
            assert spec["integrator"]["beauty"] == dict(
                type=r["integrator"], max_depth=12, rr_depth=5
            )
        if not guides:
            spec["integrator"] = spec["integrator"]["beauty"]
        scene = mi.load_dict(spec)
        assert list(scene.sensors()[0].film().size()) == [256, 256]
        if guides:
            assert list(scene.integrator().aov_names()) == [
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
        return scene

    def scenes(self, pid):
        """Prepare the required scene variants and time their setup separately."""
        t = ns()
        result = {g: self.scene(pid, g) for g in (False, True)}
        self.dr.sync_thread()
        return result, elapsed(t)

    def acquire(self, scene, m, draws, retain=False, extract_only=False):
        """E07 CPU acquisition. Retention and extraction-only paths are pilot diagnostics."""
        batch = m["spp"] // len(draws)
        assert batch * len(draws) == m["spp"] and (m["mode"] == "native" or batch == 1)
        fire = m["solver"] == "firefly"
        assert not fire or batch == 1
        samples = []
        t = ns()
        stats = original.Stats(fire, False)
        render_ns = copy_ns = 0
        for seed in draws:
            a = ns()
            v = self.mi.render(scene, seed=seed, spp=batch)
            self.dr.eval(v)
            self.dr.sync_thread()
            b = ns()
            pixels = np.asarray(v, dtype=np.float32).copy()
            c = ns()
            render_ns += b - a
            copy_ns += c - b
            if len(draws) > 1 and not extract_only:
                stats.add(pixels)
            if retain or extract_only:
                samples.append(pixels)
        if extract_only:
            return samples, dict(
                render_s=render_ns / 1e9,
                copy_s=copy_ns / 1e9,
                total_s=elapsed(t),
                render_calls=len(draws),
                render_batch=batch,
            )
        means = (stats.total / stats.n).astype("f") if len(draws) > 1 else pixels
        bundle = original.unpack(means)
        split = ns()
        maps = stats.maps(bundle) if fire else {}
        end = ns()
        return (
            bundle,
            maps,
            dict(
                render_s=render_ns / 1e9,
                copy_s=copy_ns / 1e9,
                stats_s=(split - t - render_ns - copy_ns) / 1e9,
                maps_s=(end - split) / 1e9,
                render_calls=len(draws),
                render_batch=batch,
                bytes_copied=pixels.nbytes * len(draws),
            ),
            samples,
        )

    def infer(self, bundle, maps, m):
        """Apply the configured denoiser or solver and separate map and setup costs."""
        y = bundle["beauty"]
        if not m["step"]:
            return y, [], None, None, 0.0, 0.0
        a = ns()
        sigma, w = original.weights(m, maps)
        b = ns()
        outputs = None
        with ExitStack() as context:
            if m["model"] == "frozen":
                th = self.torch
                noise = self.sigma_tensor(sigma, "cpu")
                outputs = []

                def denoise(image):
                    """Round-trip one linear RGB frame through the encoded CPU network."""
                    x = th.from_numpy(image).permute(2, 0, 1)[None]
                    encoded = self.net(self.hdr.encode(x), noise)
                    outputs.append(encoded)
                    return self.hdr.decode(encoded)[0].permute(1, 2, 0).contiguous().numpy()
            elif m["model"] == "oidn":
                denoise = context.enter_context(self.dev.filter(bundle["albedo"], bundle["normal"]))
            else:
                assert m["model"] == "oidn-rgb" and "normal" not in bundle
                denoise = context.enter_context(RGBFilter(self.dev, y.shape))
            c = ns()
            z, h = original.solve(y, w, m, denoise)
        return z, h, outputs, w, (b - a) / 1e9, (c - b) / 1e9

    def measure(self, scene, m, draws):
        """Time the complete pipeline before computing hashes and diagnostics."""
        # Drain pending renderer work on both sides of the timer
        # so a trial pays for its own execution.
        self.dr.sync_thread()
        cpu = time.process_time()
        start = ns()
        b, maps, times, _ = self.acquire(scene, m, draws)
        z, h, outputs, w, weight, setup = self.infer(b, maps, m)
        z = np.ascontiguousarray(z)
        self.dr.sync_thread()
        total = elapsed(start)
        proc = time.process_time() - cpu
        # All diagnostics and hashes follow the clock boundary.
        y = b["beauty"]
        assert y.shape == z.shape == (256, 256, 3) and y.dtype == z.dtype == np.float32
        assert np.isfinite(z).all() and np.isfinite(y).all() and len(h) == m["step"]
        assert not h or h[0][6] is y
        if outputs is not None:
            assert len(outputs) == m["step"] and all(
                v.device.type == "cpu" and v.dtype == self.torch.float32 for v in outputs
            )
        if w is not None:
            assert (
                w.dtype == np.float32
                and w.min() > 0
                and abs(w.mean(dtype=float) - m["rho"]) <= TOL["mean_w"]
            )
        traces = original.diagnostics(h, w, outputs)
        call_s = sum(v["denoiser_s"] for v in traces)
        sub = sum(times[k] for k in COMPONENTS[:4]) + weight + setup + call_s
        assert total >= sub - 1e-7
        first = h[0][4] if h else z
        acquisition = times["render_s"] + times["copy_s"]
        prep = times["stats_s"] + times["maps_s"] + weight + setup
        arrays = {"input": y, "prediction": z, "first": first}
        if m["guides"]:
            arrays["guide"] = np.dstack([b[k] for k in GUIDES])
            assert np.isfinite(arrays["guide"]).all()
        if w is not None:
            arrays["w"] = w
        info = dict(
            **times,
            total_s=total,
            acquisition_s=acquisition,
            inference_s=total - acquisition,
            preprocess_s=prep,
            weight_s=weight,
            setup_s=setup,
            denoiser_s=call_s,
            solver_sync_s=total - sub,
            process_s=proc,
            effective_cores=proc / total,
            calls=len(h),
            w_min=float(w.min()) if w is not None else None,
            w_mean=float(w.mean(dtype=float)) if w is not None else None,
            w_max=float(w.max()) if w is not None else None,
        )
        info.update(
            {
                k + "_sha256": digest(arrays[k]) if k in arrays else ""
                for k in ("input", "prediction", "first", "w", "guide")
            }
        )
        info["second_sha256"] = digest(h[1][4]) if len(h) > 1 else ""
        return info, arrays, traces
