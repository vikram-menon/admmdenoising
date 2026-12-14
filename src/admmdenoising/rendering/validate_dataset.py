"""Check the saved render bundles and diagnose the glossy pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .render_dataset import atomic_json, read_record
from .scenes import layouts


def layout_folder(root, layout):
    """Resolve the storage directory for one pilot layout."""
    split = "held_out" if layout["split"] == "heldout" else layout["split"]
    return root / split / layout["id"]


def luminance(rgb):
    """Project linear RGB onto a single luminance channel."""
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def rmse(value):
    """Measure the root mean squared difference between aligned arrays."""
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def check_layout(folder):
    """Validate hashes, distinct seeds and channel arrays before returning both render streams."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    size = settings["resolution"]
    seen = set()
    inputs, references = [], []
    for record in manifest["records"]:
        path = folder / record["file"]
        identity = record["identity"]
        seeds = set(identity["seeds"])
        if (
            record != read_record(path)
            or seen & seeds
            or len(seeds) != len(identity["seeds"])
            or identity["settings"] != settings
        ):
            raise ValueError(f"Invalid provenance or hash for {path}")
        seen.update(seeds)
        with np.load(path, allow_pickle=False) as bundle:
            for name, tail in (("beauty", (3,)), ("albedo", (3,)), ("normal", (3,)), ("depth", ())):
                image = bundle[name]
                if (
                    image.shape != (size, size, *tail)
                    or image.dtype != np.float32
                    or not np.isfinite(image).all()
                ):
                    raise ValueError(f"Invalid {name} in {path}")
            albedo, normal, depth = bundle["albedo"], bundle["normal"], bundle["depth"]
            if (
                albedo.min() < -1e-5
                or albedo.max() > 1 + 1e-5
                or np.linalg.norm(normal, axis=-1).max() > 1 + 1e-5
                or depth.min() <= 0
            ):
                raise ValueError(f"Invalid guide range in {path}")
            beauty = bundle["beauty"]
            if identity["kind"] == "input":
                samples = bundle["samples"]
                if (
                    samples.shape != (identity["spp"], size, size, 3)
                    or samples.dtype != np.float32
                    or len(seeds) != identity["spp"]
                    or not np.isfinite(samples).all()
                    or not np.array_equal(
                        samples.mean(0, dtype=np.float64).astype(np.float32), beauty
                    )
                ):
                    raise ValueError(f"Saved samples do not reproduce {path}")
                inputs.append(
                    {
                        "file": path.name,
                        "spp": identity["spp"],
                        "repeat": identity["repeat"],
                        "beauty": beauty,
                        "samples": samples,
                    }
                )
            else:
                batches = identity["spp_per_batch"]
                if sum(batches) != identity["spp"] or len(seeds) != len(batches):
                    raise ValueError(f"Invalid reference sample counts in {path}")
                references.append({"repeat": identity["repeat"], "beauty": beauty})
    if len(references) != 2 or {entry["repeat"] for entry in references} != {1, 2}:
        raise ValueError(f"Expected two independent references for {folder.name}")
    return inputs, references, seen, manifest


def pilot_metrics(inputs, references):
    """Test reference agreement and distinguish isolated bright samples from stable highlights."""
    a, b = (luminance(entry["beauty"]) for entry in references)
    target = (a + b) / 2
    scale = float(np.quantile(target, 0.99))
    bright = target >= scale
    dim = target <= np.quantile(target, 0.25)
    delta = np.abs(a - b)
    stable_bright = bright & (delta <= 0.25 * target)
    reference_rmse = rmse(delta)
    dim_reference_rmse = rmse(delta[dim])
    comparisons = []
    for entry in inputs:
        observation = luminance(entry["beauty"])
        samples = luminance(entry["samples"])
        share = samples.max(axis=0) / np.maximum(samples.sum(axis=0), 1e-12)
        error = observation - target
        # Demand an excess well above the disagreement between references. A real highlight can
        # also have one unusually bright sample.
        candidates = (
            (share >= 0.55)
            & (error > np.maximum(0.20 * scale, target))
            & (error > 5 * delta)
            & ~stable_bright
        )
        point = None
        if candidates.any():
            y, x = np.unravel_index(np.argmax(np.where(candidates, error, -np.inf)), error.shape)
            point = {
                "x": int(x),
                "y": int(y),
                "share": float(share[y, x]),
                "noisy": float(observation[y, x]),
                "reference_a": float(a[y, x]),
                "reference_b": float(b[y, x]),
                "samples": samples[:, y, x].tolist(),
            }
        comparisons.append(
            {
                "file": entry["file"],
                "spp": entry["spp"],
                "repeat": entry["repeat"],
                "firefly_pixels": int(candidates.sum()),
                "peak_firefly": point,
                "luminance_rmse": rmse(error),
                "dim_rmse": rmse(error[dim]),
            }
        )
    reference_ok = all(
        reference_rmse <= 0.5 * entry["luminance_rmse"]
        and dim_reference_rmse <= 0.5 * entry["dim_rmse"]
        for entry in comparisons
    )
    bright_fraction = float(stable_bright.sum() / bright.sum())
    # Require bright pixels outside the upper border, which can contain an emitter.
    interior = stable_bright.copy()
    interior[: target.shape[0] // 5] = False
    highlight = np.unravel_index(np.argmax(np.where(interior, target, -np.inf)), target.shape)
    stable_count = int(interior.sum())
    firefly_runs = sum(row["firefly_pixels"] > 0 for row in comparisons)
    return {
        "pass": bool(
            reference_ok and bright_fraction >= 0.80 and stable_count >= 12 and firefly_runs >= 2
        ),
        "reference_ok": reference_ok,
        "reference_luminance_rmse": reference_rmse,
        "dim_reference_rmse": dim_reference_rmse,
        "bright_pixel_stability": bright_fraction,
        "interior_stable_highlight_pixels": stable_count,
        "highlight_xy": [int(highlight[1]), int(highlight[0])],
        "firefly_runs": firefly_runs,
        "luminance_p99": scale,
        "observations": comparisons,
    }


def pilot_figure(path, inputs, references, metrics):
    """Show the pilot and both references at one exposure with matched detail crops."""
    rows = [
        ("Raw pilot", inputs[0]["beauty"]),
        ("Reference A", references[0]["beauty"]),
        ("Reference B", references[1]["beauty"]),
    ]
    observations = [row for row in metrics["observations"] if row["peak_firefly"]]
    firefly = max(observations, key=lambda row: row["peak_firefly"]["noisy"], default=None)
    if firefly:
        rows[0] = (
            firefly["file"],
            next(row["beauty"] for row in inputs if row["file"] == firefly["file"]),
        )
    n = rows[0][1].shape[0]
    exposure = max(metrics["luminance_p99"], 1e-8)
    points = [(metrics["highlight_xy"], "#61d7ff", "Highlight crop")]
    if firefly:
        point = firefly["peak_firefly"]
        points.append(((point["x"], point["y"]), "#ff9d54", "Firefly crop"))
    crop_width = min(n, 96)
    panel = Image.new("RGB", (3 * n, n + 26 + len(points) * (crop_width + 22)), "#161616")
    for index, (label, rgb) in enumerate(rows):
        value = np.maximum(rgb / exposure, 0)
        value = ((value / (1 + value)) ** (1 / 2.2) * 255).astype(np.uint8)
        image = Image.fromarray(value)
        panel.paste(image, (index * n, 26))
        draw = ImageDraw.Draw(panel)
        draw.text((index * n + 7, 7), label, fill="white")
        for crop_index, ((x, y), color, crop_label) in enumerate(points):
            px, py = x + index * n, y + 26
            draw.rectangle((px - 5, py - 5, px + 5, py + 5), outline=color, width=1)
            top = n + 26 + crop_index * (crop_width + 22)
            draw.text((index * n + 7, top + 4), crop_label, fill=color)
            width = min(n, 21)
            left = min(max(x - width // 2, 0), n - width)
            upper = min(max(y - width // 2, 0), n - width)
            crop = image.crop((left, upper, left + width, upper + width))
            panel.paste(
                crop.resize((crop_width, crop_width), Image.Resampling.NEAREST),
                (index * n + 7, top + 22),
            )
    panel.save(path)


def reference_agreement(inputs, references):
    """Quantify the noise floor using the two independent reference streams."""
    a, b = (luminance(entry["beauty"]) for entry in references)
    target = (a + b) / 2
    dim = target <= np.quantile(target, 0.25)
    observations = [luminance(entry["beauty"]) - target for entry in inputs if entry["spp"] == 32]
    return {
        "luminance_rmse": rmse(a - b),
        "dim_luminance_rmse": rmse((a - b)[dim]),
        "min_32spp_luminance_rmse": min(rmse(value) for value in observations),
        "min_32spp_dim_luminance_rmse": min(rmse(value[dim]) for value in observations),
    }


def main():
    """Validate the rendered layouts and report reference agreement and pilot diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    all_seeds = set()
    index = []
    for layout in layouts():
        if args.pilot and layout["id"] != "glossy-dev":
            continue
        folder = layout_folder(args.root, layout)
        flat_folder = args.root / layout["id"]
        if not folder.exists() and flat_folder.is_dir():
            folder = flat_folder
        inputs, references, seeds, manifest = check_layout(folder)
        expected = {(spp, replicate) for spp in (8, 32) for replicate in range(1, 4)}
        if (
            all_seeds & seeds
            or len(inputs) != 6
            or manifest["settings"]["layout"] != layout
            or {(entry["spp"], entry["repeat"]) for entry in inputs} != expected
        ):
            raise ValueError(f"Missing repeats or overlapping seeds in {folder}")
        all_seeds.update(seeds)
        index.append(
            {
                **layout,
                "manifest": (folder.relative_to(args.root) / "manifest.json").as_posix(),
                "reference_agreement": reference_agreement(inputs, references),
            }
        )
        if layout["id"] == "glossy-dev":
            metrics = pilot_metrics(inputs, references)
            diagnostics = args.root if folder.parent == args.root else args.root / "pilot"
            diagnostics.mkdir(exist_ok=True)
            atomic_json(diagnostics / "glossy-pilot.json", metrics)
            pilot_figure(diagnostics / "glossy-pilot.png", inputs, references, metrics)
            print(
                json.dumps({key: value for key, value in metrics.items() if key != "observations"}),
                flush=True,
            )
            if not metrics["pass"]:
                raise SystemExit("The glossy pilot did not pass")
    if not args.pilot:
        atomic_json(args.root / "dataset.json", {"layouts": index, "render_seeds": len(all_seeds)})
    print(f"Verified {len(index)} layout(s) and {len(all_seeds)} distinct render seeds.")


if __name__ == "__main__":
    main()
