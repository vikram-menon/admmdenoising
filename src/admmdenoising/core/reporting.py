"""Build held-out metric tables and matched figures from the saved predictions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment_data import cases, read_json, sha256, write_json
from .metrics import HDRMetrics, rms
from .weights import LUMA

CONTRASTS = (
    ("ffdnet-firefly", "ffdnet-scalar"),
    ("ffdnet-variance-firefly", "ffdnet-scalar"),
    ("oidn-firefly", "oidn-scalar"),
    ("oidn-variance-firefly", "oidn-scalar"),
    ("ffdnet-shuffled", "ffdnet-firefly"),
    ("ffdnet-confidence-blend", "ffdnet-firefly"),
    ("ffdnet-spatial", "ffdnet-firefly"),
    ("tuned-uniform", "ffdnet-firefly"),
    ("tuned-spatial", "ffdnet-spatial"),
    ("tuned-spatial", "tuned-uniform"),
)
METRICS = (
    "rgb_rmse",
    "rgb_rmse_ref2",
    "luminance_rmse",
    "dim_bias",
    "dim_rmse",
    "dim_low_variance_bias",
    "dim_low_variance_rmse",
    "bright_outliers",
    "highlight_bias",
    "highlight_rmse",
    "method_seconds",
    "estimated_total_seconds",
)


def write_csv(path, rows):
    """Serialize each observation under the same ordered column names."""
    if not rows:
        raise ValueError(f"Expected rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(folder, case):
    """Read previously stored predictions for this case without running inference."""
    path = folder / "comparison" / case.key
    metrics = read_json(path / "metrics.json")
    if metrics["case"] != case.key or metrics["input_sha256"] != case.input_record["sha256"]:
        raise ValueError(f"Metrics provenance disagrees for {case.key}")
    with np.load(path / "images.npz", allow_pickle=False) as arrays:
        return metrics["results"], dict(arrays)


def summary_row(fields, entries, keys=METRICS):
    """Combine group identifiers with the count, mean and sample deviation of each metric."""
    stats = {"n": len(entries)}
    for m in keys:
        values = [entry[m] for entry in entries]
        stats[f"{m}_mean"] = mean(values)
        stats[f"{m}_sd"] = stdev(values)
    return {**fields, **stats}


def stable_display(image, white):
    # Use one display transform across all methods on a layout.
    """Apply one white point across all methods for a comparable display."""
    scale = np.arcsinh(white / 0.03)
    return np.clip(np.arcsinh(np.maximum(image, 0) / 0.03) / scale, 0, 1) ** (1 / 2.2)


def crop_region(image, center, size=64):
    """Return array slices and an (x, y, width, height) box that stays inside the frame."""
    y, x = center
    top = int(np.clip(y - size // 2, 0, image.shape[0] - size))
    left = int(np.clip(x - size // 2, 0, image.shape[1] - size))
    return np.s_[top : top + size, left : left + size], [left, top, size, size]


def export_figures(folder, stored, strength):
    """Save matched overview and detail panels and return their source cases and crops."""
    folder.mkdir(parents=True, exist_ok=True)
    overview = []
    for layout in sorted({case.layout for case, *_ in stored}):
        candidates = sorted(
            [entry for entry in stored if entry[0].layout == layout and entry[0].spp == 8],
            key=lambda entry: entry[1]["raw"]["rgb_rmse"],
        )
        # Choose the median noisy error of the three repeats before looking at denoiser scores.
        overview.append(candidates[1])

    columns = (
        ("raw", "8 spp input"),
        ("ffdnet-scalar", "FFDNet scalar"),
        ("ffdnet-firefly", "FFDNet firefly"),
        ("oidn-firefly", "OIDN firefly"),
        ("reference", "Reference"),
        ("weight-firefly", "Firefly penalty / rho"),
    )
    fig, axes = plt.subplots(2, 6, figsize=(12.3, 4.55), layout="constrained")
    for i, (case, _, images, _) in enumerate(overview):
        white = np.quantile(images["reference"], 0.995)
        for j, (key, label) in enumerate(columns):
            ax = axes[i, j]
            if j == len(columns) - 1:
                colored = ax.imshow(images[key], vmin=1 - strength, vmax=1 + strength, cmap="magma")
                fig.colorbar(colored, ax=ax, shrink=0.75, ticks=[1 - strength, 1, 1 + strength])
            else:
                ax.imshow(stable_display(images[key], white))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{case.layout}\n8 spp, seed repeat {case.repeat}", fontsize=9)
    fig.savefig(folder / "heldout-overview.png", dpi=155, facecolor="white")
    plt.close(fig)

    glossy = next(entry for entry in overview if entry[0].family == "glossy")
    dim_failure = max(
        (entry for entry in stored if entry[0].family == "rooms"),
        key=lambda entry: (
            entry[1]["tuned-uniform"]["dim_rmse"] - entry[1]["ffdnet-firefly"]["dim_rmse"]
        ),
    )
    fig, axes = plt.subplots(2, 6, figsize=(12.3, 4.6), layout="constrained")
    crops = []
    for i, (case, _, images, hdr) in enumerate((glossy, dim_failure)):
        ref = images["reference"]
        if i == 0:
            error = (images["raw"] - ref) @ LUMA
            fields = [
                ("raw", "Input"),
                ("ffdnet-scalar", "FFDNet scalar"),
                ("ffdnet-firefly", "FFDNet firefly"),
                ("oidn-firefly", "OIDN firefly"),
                ("reference", "Reference"),
                ("weight-firefly", "Penalty / rho"),
            ]
            description = "Glossy raw outlier"
        else:
            tuned = np.abs((images["tuned-uniform"] - ref) @ LUMA)
            frozen = np.abs((images["ffdnet-firefly"] - ref) @ LUMA)
            error = np.where(hdr.dim, tuned - frozen, -np.inf)
            fields = [
                ("raw", "Input"),
                ("ffdnet-firefly", "Frozen uniform"),
                ("tuned-uniform", "Tuned uniform"),
                ("tuned-spatial", "Tuned spatial"),
                ("reference", "Reference"),
                ("weight-firefly", "Penalty / rho"),
            ]
            description = "Rooms dim-region regression"
        center = np.unravel_index(np.argmax(error), error.shape)
        region, bounds = crop_region(ref, center)
        crops.append({"case": case.key, "selection": description, "crop_xywh": bounds})
        white = np.quantile(ref, 0.995)
        for j, (key, label) in enumerate(fields):
            ax = axes[i, j]
            if key == "weight-firefly":
                colored = ax.imshow(
                    images[key][region], vmin=1 - strength, vmax=1 + strength, cmap="magma"
                )
                fig.colorbar(colored, ax=ax, shrink=0.75, ticks=[1 - strength, 1, 1 + strength])
            else:
                ax.imshow(stable_display(images[key][region], white))
            ax.set_title(label, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(
                    f"{description}\n{case.spp} spp, seed repeat {case.repeat}", fontsize=9
                )
    fig.savefig(folder / "heldout-paired-crops.png", dpi=155, facecolor="white")
    plt.close(fig)
    return {"overview": [entry[0].key for entry in overview], "crops": crops}


def main():
    """Join saved pilot predictions and scores into paired summaries and image panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/renders"))
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/held-out"))
    parser.add_argument("--tuned", type=Path, default=Path("artifacts/training/evaluation"))
    parser.add_argument("--report", type=Path, default=Path("report"))
    args = parser.parse_args()

    settings = read_json(args.settings)
    config = settings["ffdnet"]["fixed"]
    manifests = {
        name: read_json(path / "run.json")
        for name, path in (("frozen", args.frozen), ("tuned", args.tuned))
    }
    for manifest in manifests.values():
        if (
            manifest["split"] != "heldout"
            or manifest["settings_sha256"] != sha256(args.settings)
            or manifest["dataset_sha256"] != sha256(args.data / "dataset.json")
        ):
            raise ValueError("Held-out runs do not share the frozen settings and dataset")
    data = list(cases(args.data, "heldout"))
    if len(data) != 12:
        raise ValueError("Expected 12 held-out observations")
    seeds, traces_table, grouped, pairs, references = (
        [],
        [],
        defaultdict(list),
        defaultdict(list),
        {},
    )
    stored = []
    for case in data:
        results, images = load_predictions(args.frozen, case)
        tuned, tuned_images = load_predictions(args.tuned, case)
        # Independently re-run the matching frozen arms in Part 5 and require identical images.
        for label, arm in (
            ("ffdnet-firefly", "frozen-uniform"),
            ("ffdnet-spatial", "frozen-spatial"),
        ):
            np.testing.assert_array_equal(images[label], tuned_images[arm])
        np.testing.assert_array_equal(images["weight-firefly"], tuned_images["weight"])
        np.testing.assert_array_equal(images["raw"], tuned_images["raw"])
        for label in ("tuned-uniform", "tuned-spatial"):
            images[label] = tuned_images[label]
            results[label] = tuned[label]
        reference = case.reference()
        with np.load(case.second_reference_path, allow_pickle=False) as arrays:
            ref2 = arrays["beauty"]
        hdr = HDRMetrics(reference, case.observation()["samples"], config)
        if case.layout not in references:
            references[case.layout] = {
                "layout": case.layout,
                "rgb_rmse_between_references": rms(ref2 - reference),
                **{
                    k: v
                    for k, v in hdr.measure(ref2).items()
                    if k in ("luminance_rmse", "dim_rmse", "highlight_rmse")
                },
            }
        images["reference"] = reference
        measurements = {}
        for method, result in results.items():
            # Re-score the prediction before using stored metrics in the report.
            if any(result[key] != value for key, value in hdr.measure(images[method]).items()):
                raise ValueError(f"Stored metrics disagree with {method} output on {case.key}")
            record = {
                "layout": case.layout,
                "spp": case.spp,
                "repeat": case.repeat,
                "method": method,
                **{key: value for key, value in result.items() if key != "history"},
                "rgb_rmse_ref2": rms(images[method].astype(np.float64) - ref2),
                "render_seconds": case.render_seconds,
                "estimated_total_seconds": case.render_seconds + result["method_seconds"],
            }
            traces = result["history"]
            for step, trace in enumerate(traces, start=1):
                traces_table.append(
                    {
                        "layout": case.layout,
                        "spp": case.spp,
                        "repeat": case.repeat,
                        "method": method,
                        "step": step,
                        **trace,
                    }
                )
            record.update(
                {
                    f"last_{key}": traces[-1][key] if traces else ""
                    for key in (
                        "primal_rms",
                        "dual_rms",
                        "x_change_rms",
                        "z_change_rms",
                        "u_change_rms",
                    )
                }
            )
            seeds.append(record)
            grouped[(case.layout, case.spp, method)].append(record)
            measurements[method] = record
        for method, baseline in CONTRASTS:
            pairs[(case.layout, case.spp, method, baseline)].append(
                {
                    metric: measurements[method][metric] - measurements[baseline][metric]
                    for metric in METRICS
                }
            )
        stored.append((case, results, images, hdr))

    tables = args.report / "results"
    write_csv(tables / "heldout-per-seed.csv", seeds)
    write_csv(tables / "heldout-iteration-traces.csv", traces_table)
    write_csv(
        tables / "heldout-by-layout-and-spp.csv",
        [
            summary_row({"layout": layout, "spp": spp, "method": method}, values)
            for (layout, spp, method), values in sorted(grouped.items())
        ],
    )
    write_csv(
        tables / "heldout-paired-differences.csv",
        [
            summary_row(
                {"layout": layout, "spp": spp, "method": method, "baseline": baseline}, values
            )
            for (layout, spp, method, baseline), values in sorted(pairs.items())
        ],
    )
    write_csv(tables / "heldout-reference-stability.csv", list(references.values()))
    strength = settings["ffdnet"]["maps"][0][1]
    figure_cases = export_figures(args.report / "figures", stored, strength)
    write_json(tables / "figure-cases.json", figure_cases)
    print(f"Verified and reported {len(seeds)} predictions from {len(data)} held-out observations")


if __name__ == "__main__":
    main()
