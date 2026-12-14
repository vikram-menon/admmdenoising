"""E06 OptiX worker. Can only read pre-hashed observation packages, never raw dataset trees."""

import hashlib
import json
import platform
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np


def sha(path):
    """Stream an input file into the digest used by the staged worker."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gpu():
    """Initialize the Mitsuba GPU backend and its synchronization interface."""
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("cuda_ad_rgb")
    return mi, dr


class Optix:
    """Bind OptiX to one observation's dimensions and optional camera-space guides."""

    def __init__(self, obs, mode="guided"):
        """Prepare the device tensors and camera transform shared by repeated calls."""
        self.mi, self.dr = gpu()
        self.mode = mode
        self.shape = obs["beauty"].shape
        h, w, _ = self.shape
        guided = mode == "guided"
        self.denoise = self.mi.OptixDenoiser(
            [w, h], albedo=guided, normals=guided, temporal=False, denoise_alpha=False
        )
        self.side = []
        if guided:
            assert obs["albedo"].shape == obs["normal"].shape == self.shape
            origin, target = obs["camera"]
            transform = (
                self.mi.ScalarTransform4f()
                .look_at(origin=origin, target=target, up=[0, 1, 0])
                .inverse()
            )
            self.side = [
                self.mi.TensorXf(obs["albedo"]),
                self.mi.TensorXf(obs["normal"]),
                self.mi.Transform4f(transform),
            ]

    def __call__(self, x):
        """Denoise a nonnegative HDR frame and synchronize before returning host RGB."""
        assert x.shape == self.shape
        # Native HDR, no history, no alpha, full frame. Recreate the world-space
        # normal tensor per call to prevent changes to its camera transform.
        guides = []
        if self.side:
            guides = [self.side[0], self.mi.TensorXf(self.side[1].numpy().copy()), self.side[2]]
        v = self.mi.TensorXf(np.maximum(x, 0))
        z = self.denoise(v, *guides)
        self.dr.eval(z)
        # Wait for queued GPU work before copying pixels or stopping the caller's timer.
        self.dr.sync_thread()
        out = np.ascontiguousarray(z.numpy(), dtype="f")
        assert out.shape == x.shape and np.isfinite(out).all()
        return out


def smoke():
    """Probe the GPU and filter with controlled inputs before scheduling real cases."""
    info = {
        "hardware": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "abi": "Mitsuba 3.7.1 dynamic OptiX API (no separately installed SDK)",
        "hdr": "native HDR recompute intensity with optixDenoiserComputeIntensity per call",
        "blend": 0,
        "temporal": False,
        "alpha": False,
        "tiling": "whole frame",
        "synchronization": "dr.eval, dr.sync_thread, CPU copy",
    }
    import drjit as dr
    import mitsuba as mi

    info.update(mitsuba=mi.__version__, drjit=dr.__version__)
    for mode in ("guided", "color"):
        try:
            tests = {}
            for case in ("constant", "impulse", "signed", "hdr", "odd"):
                n = 255 if case == "odd" else 256
                x = np.full((n, n, 3), 0.1, "f")
                if case == "impulse":
                    x[30, 52] = 1
                if case == "signed":
                    x[0:70] = -0.25
                if case == "hdr":
                    x[26:38] = 18
                normal = np.zeros_like(x)
                normal[..., 2] = -1
                obs = dict(
                    beauty=x,
                    normal=normal,
                    albedo=np.full_like(x, 0.3),
                    camera=[[0, 2, -3], [0, 0.2, 0]],
                )
                t = perf_counter()
                d = Optix(obs, mode)
                z = d(x)
                _ = d(x * 0.5)
                rerun = d(x)
                delta = float(np.max(abs(rerun - z)))
                assert delta < 1e-6, delta
                tests[case] = dict(
                    max_diff=delta,
                    shape=list(z.shape),
                    low=float(z.min()),
                    high=float(z.max()),
                    seconds=perf_counter() - t,
                )
                del d
            info.update(supported=True, mode=mode, smoke=tests)
            break
        except Exception as exc:
            info[mode + "_error"] = repr(exc)[-1500:]
    else:
        info["supported"] = False
    return info


def run_case(folder, spec, mode):
    """Check a staged observation and its maps before executing the requested trajectories."""
    from admmdenoising.baselines.development import timed
    from admmdenoising.studies.pooled_variance.maps import Maps
    from admmdenoising.studies.pooled_variance.metrics import rms
    from admmdenoising.studies.sample_statistics.engine import continuation, digest, forward

    src = Path(spec["input"])
    assert sha(src) == spec["sha256"]
    with np.load(src, allow_pickle=False) as f:
        data = dict(f)
    y = data["beauty"]
    assert digest(y) == spec["y"] and y.shape == (256, 256, 3)
    # Only the grid scorer receives development targets. All full outputs are scored locally.
    refs = {}
    if spec["grid_sha256"] is not None:
        assert spec["split"] == "dev-v2" and spec["stage"] == "grid"
        target_file = Path(str(src) + ".refs")
        assert sha(target_file) == spec["grid_sha256"]
        with np.load(target_file, allow_pickle=False) as f:
            a, b = f["A"].astype(float), f["B"].astype(float)
        refs = {"mean": (a + b) / 2, "A": a, "B": b}
    assert set(data) == {"beauty", "camera", "normal", "albedo", "fire", "pooled", "flat"}
    maps = Maps.__new__(Maps)
    maps.fire, maps.pooled, maps.flat = [data.pop(k) for k in ("fire", "pooled", "flat")]
    maps.times = spec["time"]
    setup_start = perf_counter()
    denoise = Optix(data, mode)
    setup = perf_counter() - setup_start
    d, first = forward(denoise, y, None)
    groups = defaultdict(dict)
    for m in spec["methods"]:
        groups[m["trajectory_id"]][m["step"]] = m
    record = dict(results=[], traces={}, check=[], setup_s=setup)
    arrays = {}
    for tid, steps in groups.items():
        req = next(iter(steps.values()))
        s = req["solver"]
        w, wt = (
            (None, 0)
            if s == "single"
            else timed(lambda: maps.weight(s, req["rho"], req["alpha"], req["permutation"]))
        )
        wh = digest(w) if w is not None else None
        assert wh == spec["weights"][tid]
        current = denoise
        if s == "scalar" and req["rho"] == 1:
            # Invariant: z+u=y at step 1, hence x_next+u=y and z_next+u_next=y.
            # Avoid magnifying a few float32 ulps in the native HDR filter. Still
            # evaluate D on every step and fail on any non-roundoff deviation.
            if spec["stage"] == "pilot":
                record["unstabilized"] = [
                    dict(k=k, rms=rms(out.astype(float) - d), max_abs=float(abs(out - d).max()))
                    for k, out, _ in continuation(y, d, first, w, [2, 8], denoise)
                ]

            def current(v, denoise=denoise):
                """Verify the unit-penalty invariant and suppress only input roundoff."""
                diff = float(abs(v - y).max())
                assert diff <= 1e-6 * max(1.0, float(abs(y).max())), diff
                record["unit_input_roundoff"] = max(diff, record.get("unit_input_roundoff", 0.0))
                return denoise(y)

        if w is None:
            outputs = [(1, d, [dict(first, step=1, solver_seconds=first["denoiser_seconds"])])]
        else:
            outputs = continuation(y, d, first, w, steps, current)
        for k, z, trace in outputs:
            if spec["stage"] == "pilot" and k == 2:
                first_again = denoise(y)
                assert np.array_equal(d, first_again)
                u = y - first_again
                weight = w[..., None]
                again = current((y + weight * (first_again - u)) / (1 + weight) + u)
                diff = float(abs(again - z).max())
                assert diff <= 1e-6
                record["check"].append(
                    dict(method=steps[k]["method"], k2_maxdiff=diff, step1=digest(first_again))
                )
            if spec["stage"] == "pilot" and req["rho"] == 1:
                error = rms(z.astype(float) - d)
                assert error < 1e-6, error
                record["check"].append(dict(method=steps[k]["method"], identity_rms=error))
            costs = maps.charges(s, "guides")
            costs.update(
                preprocessing_s=0.0,
                conditioning_s=0.0,
                weight_s=wt,
                inference_s=trace[-1]["solver_seconds"],
            )
            stamp = digest(z)
            row = dict(
                **steps[k],
                **costs,
                total_s=sum(costs.values()),
                setup_s=setup,
                warmup_s=0.0,
                denoiser_s=sum(t["denoiser_seconds"] for t in trace),
                c_sha256=None,
                w_sha256=wh,
                w_mean=float(w.mean(dtype=float)) if w is not None else None,
                input_digest=spec["y"],
                prediction_sha256=stamp,
                status="ok",
                scores={},
            )
            if refs:
                for ref, target in refs.items():
                    err = rms(z - target)
                    raw = rms(y - target)
                    row["scores"][ref] = dict(
                        rgb_rmse=err,
                        raw_rgb_rmse=raw,
                        q=err / raw if raw else None,
                        zero_denominator=not raw,
                    )
            else:
                arrays[stamp[:24]] = z
                row["array"] = stamp[:24]
            record["results"].append(row)
            record["traces"][tid] = trace
        assert w is None or digest(w) == wh
    del denoise
    folder.mkdir(exist_ok=True, parents=True)
    if arrays:
        np.savez(folder / "arrays.npz", **arrays)
    (folder / "record.json").write_text(json.dumps(record, allow_nan=False))


def batch(plan):
    """Resume a staged job by skipping case folders with completed records."""
    config = json.loads(Path(plan).read_text())
    if config["stage"] == "locked":
        assert len(config["lock"]) == 64
    root = Path(config["name"])
    for spec in config["items"]:
        assert spec["stage"] == config["stage"]
        assert spec["split"] == ("audit-v2" if spec["stage"] == "locked" else "dev-v2")
        folder = root / spec["id"]
        if not (folder / "record.json").exists():
            run_case(folder, spec, config["mode"])
    name = root.with_suffix(".tar")
    with tarfile.open(name, "w") as tf:
        for path in root.glob("*/*"):
            tf.add(path, arcname=path.relative_to(root).as_posix())
    return dict(
        file=name.name,
        bytes=name.stat().st_size,
        sha256=sha(name),
        gpu_memory=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], text=True
        ).strip(),
    )


if __name__ == "__main__":
    print("E06_RESULT", json.dumps(smoke() if sys.argv[1] == "smoke" else batch(sys.argv[1])))
