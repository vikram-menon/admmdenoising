"""Render a whole layout and extend both streams in lockstep."""

import json
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np

from .data import (
    INPUTS,
    canonical,
    filename,
    flagged,
    read_json,
    ref_qa,
    seeds,
    sha256,
    sources,
    validate_bundle,
    write_json,
)
from .scenes import build


def runtime(endpoint, requested):
    """Check the requested rendering endpoint and capture the CUDA runtime identity."""
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    assert requested in gpu and requested in ("L4", "T4")
    mi.set_variant("cuda_ad_rgb")
    assert mi.variant() == "cuda_ad_rgb" and mi.__version__ == "3.7.1" and dr.__version__ == "1.2.0"
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    return dict(
        endpoint=endpoint,
        gpu=gpu,
        variant=mi.variant(),
        mitsuba=mi.__version__,
        drjit=dr.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
    )


def unpack(buf):
    """Split the renderer output and zero invalid normals and reflectance values."""
    out = dict(
        beauty=buf[..., :3].copy(),
        albedo=buf[..., 3:6].copy(),
        normal=buf[..., 6:9].copy(),
        depth=buf[..., 9].copy(),
    )
    out["valid"] = out["depth"] > 0
    for key in ("normal", "albedo"):
        out[key][~out["valid"]] = 0
    return out


def render(rec, env, output=Path("."), meshes=Path(".")):
    """Render six observations and extend both references until the noise check passes."""
    start = time.perf_counter()
    folder = output / rec["id"]
    folder.mkdir(exist_ok=True)
    for part in rec.get("parts", []):
        assert sha256(meshes / part["file"]) == part["hash"]
    scene = mi.load_dict(build(mi, rec, meshes))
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
    meta = dict(
        runtime=env,
        code=sources(),
        id=rec["id"],
        recipe_sha256=canonical(rec),
        resolution=256,
        integrator=rec["integrator"],
        files={},
        qa=[],
        exposure=1,
        depth=12,
        rr_depth=5,
        guides="albedo, signed world shading normal, ray distance, positive mean distance validity",
        sampling="independent, box filter, linear RGB, 64 spp reference batches",
    )

    def draw(seed, spp):
        """Render beauty and auxiliary channels at one seed and sample count."""
        a = np.asarray(mi.render(scene, seed=seed, spp=spp), dtype="f")
        assert a.shape == (256, 256, 10) and np.isfinite(a).all() and a[..., :3].min() >= 0
        return a.copy()

    def save(s, r, d, n, elapsed):
        """Validate the bundle and record its checksum, seeds and elapsed time."""
        validate_bundle(d, s)
        p = folder / filename(s, r)
        np.savez_compressed(p, **d)
        meta["files"][p.name] = dict(
            bytes=p.stat().st_size,
            sha256=sha256(p),
            seeds=seeds(rec, s, r, n),
            spp=s or n,
            repeat=r,
            seconds=elapsed,
        )

    raw = []
    for s, r in INPUTS:
        tick = time.perf_counter()
        # Keep one RGB image per ray for downstream variance and dominance estimates.
        stack = np.stack([draw(seed, 1) for seed in seeds(rec, s, r)])
        d = unpack(stack.mean(0, dtype=np.float64).astype("f"))
        d["samples"] = stack[..., :3].copy()
        if s == 32:
            raw.append(d["beauty"])
        save(s, r, d, 0, time.perf_counter() - tick)
    totals = [np.zeros((256, 256, 10), float) for _ in (1, 2)]
    times = [0.0, 0.0]
    prev = 0
    for n in (4096, 8192, 16384):
        refs = []
        for j in (0, 1):
            tick = time.perf_counter()
            # Resume at the first unused 64-sample batch. Convert batch means back to sums before
            # extending each independent reference.
            for seed in seeds(rec, 0, j + 1, n)[prev // 64 :]:
                totals[j] += draw(seed, 64).astype(float) * 64
            times[j] += time.perf_counter() - tick
            refs.append(unpack((totals[j] / n).astype("f")))
        qa = ref_qa(refs[0]["beauty"], refs[1]["beauty"], raw)
        meta["qa"].append(dict(spp=n, regions=qa))
        if not flagged(qa):
            break
        prev = n
    for j in (0, 1):
        save(0, j + 1, refs[j], n, times[j])
    meta.update(seconds=time.perf_counter() - start, reference_spp=n)
    write_json(folder / "manifest.json", meta)
    dest = folder.with_suffix(".tar")
    with tarfile.open(dest, "w") as tar:
        for name in [*meta["files"], "manifest.json"]:
            tar.add(folder / name, arcname=name)
    print(
        "E05_EXPORT "
        + json.dumps(
            dict(
                sha256=sha256(dest),
                bytes=dest.stat().st_size,
                manifest=sha256(folder / "manifest.json"),
                seconds=meta["seconds"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    e = runtime(*sys.argv[1:3])
    print("E05_GPU " + json.dumps(e), flush=True)
    if len(sys.argv) > 3:
        render(read_json(Path("recipes.json"))[sys.argv[3]], e)
