"""Generate and resume the Part 1 Mitsuba data bundles."""

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np

from admmdenoising.paths import source_file

from .scenes import layouts, scene_dict


def file_digest(path):
    """Compute a content fingerprint for the rendered file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    """Publish a complete JSON record by replacing its destination in one step."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def read_record(path):
    """Return the sidecar only if the current bundle still matches its checksum."""
    try:
        value = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if file_digest(path) == value["sha256"]:
            return value
    except (OSError, ValueError, KeyError):
        pass
    return None


def save_record(path, identity, arrays, elapsed):
    """Flush and test the compressed arrays before publishing their checksum and timing."""
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    with zipfile.ZipFile(temp) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt array {bad} in {temp}")
    checksum = file_digest(temp)
    # Publish the bundle first. An interruption before the sidecar update leaves a mismatch that
    # read_record will reject.
    temp.replace(path)
    record = {
        "identity": identity,
        "file": path.name,
        "sha256": checksum,
        "bytes": path.stat().st_size,
        "seconds": round(elapsed, 3),
    }
    atomic_json(path.with_suffix(".json"), record)
    print(f"saved {path.name} ({elapsed:.1f} render seconds)", flush=True)
    return record


def render_channels(scene, seed, spp, shape):
    """Render one seed and require finite RGB, albedo, normal and depth channels."""
    image = np.asarray(mi.render(scene, seed=seed, spp=spp), dtype=np.float32)
    if image.shape != (*shape, 10) or not np.all(np.isfinite(image)):
        raise RuntimeError(f"Unexpected or nonfinite render buffer: {image.shape}")
    return image


def unpack(image):
    """Split the packed ten-channel render into named views in integrator order."""
    return {
        "beauty": image[..., :3],
        "albedo": image[..., 3:6],
        "normal": image[..., 6:9],
        "depth": image[..., 9],
    }


def seed_range(layout_index, record_index, count):
    # Blocks have room to increase reference spp without shifting existing seeds.
    """Reserve deterministic sample seeds for this layout and stream."""
    start = 1 + 100_000 * layout_index + 10_000 * record_index
    if count > 10_000:
        raise ValueError("Seed block exhausted")
    return list(range(start, start + count))


def build_layout(args, layout_index, layout, versions):
    """Resume one layout, generating missing input and reference streams and their manifest."""
    folder = args.output / layout["id"]
    folder.mkdir(parents=True, exist_ok=True)
    shape = (args.resolution, args.resolution)
    scale = args.glossy_light_scale if layout["family"] == "glossy" else 1.0
    settings = {
        "layout": layout,
        "resolution": args.resolution,
        "glossy_light_scale": scale,
        "versions": versions,
        "channels": {
            "beauty": "linear RGB",
            "albedo": "diffuse reflectance RGB",
            "normal": "signed world-space shading normal, sample mean",
            "depth": "world units along the camera ray, sample mean",
        },
        "sampler": "independent",
        "filter": "box",
    }
    scene = None

    def ensure_scene():
        """Load geometry only for missing renders and verify the integrator's channel order."""
        nonlocal scene
        if scene is None:
            scene = mi.load_dict(scene_dict(mi, layout, args.resolution, scale))
            names = list(scene.integrator().aov_names())
            expected = [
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
            if names != expected:
                raise RuntimeError(f"Unexpected Mitsuba AOV schema: {names}")
        return scene

    records = []
    for spp_index, spp in enumerate((8, 32)):
        for repeat in range(args.repeats):
            path = folder / f"input-{spp:02d}spp-r{repeat + 1}.npz"
            seeds = seed_range(layout_index, 3 * spp_index + repeat, spp)
            identity = {
                "settings": settings,
                "spp": spp,
                "seeds": seeds,
                "kind": "input",
                "repeat": repeat + 1,
            }
            record = read_record(path)
            if record is not None and record["identity"] == identity:
                records.append(record)
                print(f"verified existing {path.name}", flush=True)
                continue
            start = time.perf_counter()
            samples = np.stack([render_channels(ensure_scene(), seed, 1, shape) for seed in seeds])
            arrays = unpack(samples.mean(axis=0, dtype=np.float64).astype(np.float32))
            arrays["samples"] = samples[..., :3].copy()
            records.append(save_record(path, identity, arrays, time.perf_counter() - start))

    spp_batches = [
        min(args.reference_batch, args.reference_spp - offset)
        for offset in range(0, args.reference_spp, args.reference_batch)
    ]
    for repeat in range(2):
        path = folder / f"reference-{repeat + 1}.npz"
        seeds = seed_range(layout_index, 6 + repeat, len(spp_batches))
        identity = {
            "settings": settings,
            "spp": args.reference_spp,
            "seeds": seeds,
            "spp_per_batch": spp_batches,
            "kind": "reference",
            "repeat": repeat + 1,
        }
        record = read_record(path)
        if record is not None and record["identity"] == identity:
            records.append(record)
            print(f"verified existing {path.name}", flush=True)
            continue
        start = time.perf_counter()
        total = np.zeros((*shape, 10), dtype=np.float64)
        for seed, spp in zip(seeds, spp_batches, strict=True):
            total += spp * render_channels(ensure_scene(), seed, spp, shape).astype(np.float64)
        arrays = unpack((total / args.reference_spp).astype(np.float32))
        records.append(save_record(path, identity, arrays, time.perf_counter() - start))

    atomic_json(folder / "manifest.json", {"settings": settings, "records": records})


def parse_args():
    """Parse command-line overrides for the experiment defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--layout", action="append", choices=[layout["id"] for layout in layouts()])
    parser.add_argument("--variant", choices=("cuda_ad_rgb", "llvm_ad_rgb"), default="cuda_ad_rgb")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--reference-spp", type=int, default=2048)
    parser.add_argument("--reference-batch", type=int, default=64)
    parser.add_argument("--glossy-light-scale", type=float, default=1.0)
    args = parser.parse_args()
    if min(args.resolution, args.reference_spp, args.reference_batch, args.glossy_light_scale) <= 0:
        parser.error("Resolution, sample counts, and light scale must be positive")
    return args


def main():
    """Render the requested layouts and record their dataset index."""
    args = parse_args()
    mi.set_variant(args.variant)
    versions = {
        "mitsuba": mi.__version__,
        "drjit": dr.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "variant": args.variant,
        "scene_source_sha256": file_digest(source_file("scenes.py")),
        "renderer_source_sha256": file_digest(Path(__file__)),
    }
    selected = set(args.layout or (layout["id"] for layout in layouts()))
    for index, layout in enumerate(layouts()):
        if layout["id"] in selected:
            print(f"Rendering {layout['id']}", flush=True)
            build_layout(args, index, layout, versions)


if __name__ == "__main__":
    main()
