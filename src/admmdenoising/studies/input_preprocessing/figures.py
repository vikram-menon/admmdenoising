"""Regenerate E04 figures, sample diagnostics and crop coordinates from verified linear arrays."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.weights import LUMA
from admmdenoising.studies.pilot_checkpoints.run import require_hash

from .methods import adaptive_gmon, grid, luminance_statistics, preprocess
from .run import paths
from .select import write_csv

INK, GREEN, BLUE, AMBER = "#152b3c", "#087965", "#2468a0", "#b3492f"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#b8c6cc",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.axisbelow": True,
    }
)
SINGLE = ["oidn-direct", "spatial-direct"]
WINNERS = ["oidn-median-3x3-8", "spatial-median-5x5-8"]
LOOPS = ["oidn-short-firefly", "spatial-short-pooled-relative"]
NAMES = ["Guided OIDN", "Spatial FFDNet 1k"]


def save(fig, report, name, manifest, **meta):
    """Save a plot and add its source and digest to the figure manifest."""
    path = report / "figures" / (name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.png")
    fig.savefig(pending, dpi=160, bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    pending.replace(path)
    manifest[name] = dict(path=path.relative_to(report).as_posix(), sha256=sha256(path), **meta)


def summary_plots(report, sel, manifest):
    """Plot error and cost for the selected pipelines and their controls."""
    with (report / "timing.csv").open() as f:
        data = {(r["split"], r["method"]): r for r in csv.DictReader(f) if r["scope"] == "all"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True, layout="constrained")
    fig.suptitle(
        "Each short loop beats all five preprocessing winners on mean q",
        fontsize=15,
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    for i, ax in enumerate(axs):
        model = ("oidn", "1k-spatial")[i]
        w = sel["choices"][model]["family"]
        names = [
            LOOPS[i],
            SINGLE[i],
            w["median"],
            w["clamp"],
            w["attenuate"],
            w["gmon"],
            w["fixed"],
        ]
        y = np.arange(len(names))[::-1]
        for offset, split, color in [(0.12, "development", BLUE), (-0.12, "legacy", GREEN)]:
            q = [float(data[split, n]["q"]) for n in names]
            ax.scatter(q, y + offset, c=color, s=40, label=split.capitalize(), zorder=3)
            ax.axvline(q[1], ls=":", lw=1, c=color)
        ax.set_title(NAMES[i], loc="left", pad=12)
        ax.set_yticks(
            y,
            [
                "Short loop¹",
                "Single pass",
                "Neighborhood cap",
                "Clamp samples",
                "Attenuation",
                "Adaptive G-MoN",
                "Fixed median",
            ],
        )
        ax.set_xlabel("Mean q against A   ·   lower is better")
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_xlim(0.185, 0.354)
        ax.set_ylim(-0.55, 6.6)
        ax.grid(axis="both", color="#e4ecee")
    axs[1].legend(frameon=False, loc="upper right")
    fig.supxlabel(
        "¹ Three guided OIDN calls with firefly weights or two spatial calls with pooled weights.  "
        "Dotted lines mark unprocessed calls.",
        fontsize=9,
    )
    save(
        fig, report, "families", manifest, source="timing.csv", reference="A", split_counts=[18, 12]
    )
    methods = [
        *SINGLE,
        *WINNERS,
        "spatial-short-scalar",
        "spatial-short-firefly",
        "spatial-short-pooled-relative",
        "spatial-eight-pooled-relative",
        "oidn-short-firefly",
        "oidn-eight-scalar",
        "oidn-weaker-firefly",
    ]
    labels = [
        "OIDN once",
        "Spatial once",
        "Cap + OIDN",
        "Cap + spatial",
        "Spatial scalar 2",
        "Spatial firefly 2",
        "Spatial pooled 2",
        "Spatial pooled 8",
        "OIDN firefly 3",
        "OIDN scalar 8",
        "OIDN weak firefly 16",
    ]
    block = [data["legacy", n] for n in methods]
    y = np.arange(len(methods))[::-1]
    fig, axs = plt.subplots(
        1,
        4,
        figsize=(13.3, 5.5),
        gridspec_kw={"width_ratios": [1, 1, 1, 1.65]},
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(
        "Pooled spatial weights lower RGB error at a cost in dark regions and time",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=15,
    )
    for ax, key, title, scale in zip(
        axs,
        ["q", "rgb_rmse", "rooms_dim_rmse"],
        ["Relative error q", "RGB RMSE × 1,000", "Rooms dim × 1,000"],
        [1, 1000, 1000],
    ):
        x = [scale * float(r[key]) for r in block]
        ax.axvline(x[0], ls=":", c=BLUE)
        ax.scatter(x, y, c=[BLUE if "oidn" in n else GREEN for n in methods], s=42, zorder=3)
        ax.margins(x=0.12)
        ax.set_title(title, fontsize=11, loc="left", pad=12)
        ax.grid(axis="y", c="#e3ebee")
        ax.tick_params(axis="y", length=0, pad=9)
    axs[0].set_yticks(y, labels)
    ax = axs[-1]
    ax.set_title("Local processing time (ms)", fontsize=11, loc="left", pad=12)
    ax.tick_params(axis="y", length=0)
    total = np.array([float(r["total_s"]) * 1000 for r in block])
    left = np.zeros_like(total)
    for key, color in (
        ("pooling_s", AMBER),
        ("preprocessing_s", "#d5a44a"),
        ("denoiser_s", "#3a6983"),
        (None, "#b2c8d4"),
    ):
        # The last segment absorbs unassigned overhead so each bar ends at the measured wall time.
        width = np.array([float(r[key]) * 1000 for r in block]) if key else total - left
        ax.barh(y, width, height=0.55, left=left, color=color)
        left += width
    for j, v in zip(y, total):
        ax.text(v + 8, j, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(0, 635)
    ax.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in [
                (AMBER, "Pool"),
                ("#d5a44a", "Cap"),
                ("#3a6983", "Denoiser"),
                ("#b2c8d4", "Other"),
            ]
        ],
        fontsize=8,
        frameon=False,
        ncol=2,
        loc="upper right",
    )
    fig.supxlabel(
        "Legacy, reference A   ·   12 images, 6 for rooms   ·   Dotted lines mark OIDN once.   "
        "Times include diagnostics and exclude rendering and setup.",
        fontsize=9,
    )
    save(
        fig,
        report,
        "cost-and-quality",
        manifest,
        reference="A",
        source="timing.csv",
        methods=methods,
    )


def display(x):
    """Compress radiance and apply the display transfer to a copy of the RGB values."""
    v = np.maximum(x, 0)
    v = v / (1 + v)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055).clip(0, 1)


def crop_sites(plan, artifact, report, checks):
    """Worst increase in absolute luminance error on actual scene data, with ties in input order."""
    sites, support, trims = {}, [], []
    for info in plan["cases"]:
        case = info["case"]
        path = artifact / case / "arrays.npz"
        require_hash(path, checks["receipts"][case]["bundle"])
        require_hash(Path(info["references"]["A"]["path"]), info["references"]["A"]["sha256"])
        require_hash(Path(info["input_path"]), info["input_sha256"])
        with np.load(info["references"]["A"]["path"]) as f:
            t = f["beauty"].astype(float) @ LUMA
        with np.load(info["input_path"]) as f:
            samples = f["samples"]
        high = t >= np.quantile(t, 0.99)
        dim = t <= np.quantile(t, 0.25)
        fields = {k: info[k] for k in ("split", "case", "family", "spp")}
        with np.load(path) as z:
            y = z["raw"]
            gmon, g, trim = adaptive_gmon(samples, 5)
            assert np.array_equal(gmon.astype(np.float32), z["alone-gmon-5"])
            for j, ch in enumerate("RGB"):
                trims.append(
                    dict(
                        **fields,
                        channel=ch,
                        gini_mean=g[..., j].mean(),
                        trimmed=int((trim[..., j] > 0).sum()),
                        pixels=t.size,
                    )
                )
            for spec in grid(plan["config"], info["spp"]):
                a = z["alone-" + spec[0]]
                changed = np.any(a != y, axis=-1)
                support.append(
                    dict(
                        **fields,
                        preprocessing=spec[0],
                        pixels=t.size,
                        changed=int(changed.sum()),
                        highlights=int(high.sum()),
                        changed_highlights=int((changed & high).sum()),
                        dim=int(dim.sum()),
                        changed_dim=int((dim & changed).sum()),
                        luminance_shift=float(((a.astype(float) - y) @ LUMA).mean()),
                    )
                )
            if info["spp"] != 8:
                continue

            def err(name):
                """Compute signed luminance error for this archived method."""
                return z[name].astype(float) @ LUMA - t

            def record(label, mask, new, base, reason):
                """Retain the largest eligible error increase and its case coordinates."""
                delta = np.abs(err(new)) - np.abs(err(base)) if base else err(new)
                delta[~mask] = -np.inf
                j, i = np.unravel_index(delta.argmax(), t.shape)
                val = float(delta[j, i])
                if label not in sites or val > sites[label]["value"]:
                    sites[label] = dict(
                        case=case,
                        x=int(i),
                        y=int(j),
                        value=val,
                        criterion=reason,
                        candidate=new,
                        baseline=base,
                        reference="A",
                        reference_luma=t[j, i],
                    )

            if info["split"] == "development":
                record(
                    "cap-highlight",
                    high,
                    "alone-median-5x5-2",
                    "raw",
                    "Max absolute error increase, top 1%",
                )
            else:
                record(
                    "adaptive-highlight",
                    high,
                    "spatial-gmon-5",
                    "spatial-direct",
                    "Max absolute error increase, top 1%",
                )
                if info["family"] == "glossy":
                    record(
                        "spike",
                        np.ones_like(high),
                        "raw",
                        None,
                        "Maximum signed raw error on legacy glossy",
                    )
                if info["family"] == "rooms":
                    v = uniform_filter(t * t, size=9) - uniform_filter(t, size=9) ** 2
                    smooth = v <= np.quantile(v, 0.25)
                    smooth[:16, :] = smooth[-16:, :] = smooth[:, :16] = smooth[:, -16:] = False
                    record(
                        "smooth",
                        smooth,
                        "oidn-gmon-5",
                        "oidn-direct",
                        "Max absolute error increase in interior bottom quartile of 9x9 reference variance",
                    )
    write_csv(report / "preprocessing-support.csv", support)
    write_csv(report / "adaptive-trimming.csv", trims)
    return sites


def crops(plan, artifact, report, sites, manifest):
    """Show selected regions at identical positions for every comparison arm."""
    cases = {c["case"]: c for c in plan["cases"]}
    rows = [
        (
            "cap-highlight",
            "Development highlight",
            ["raw", "alone-median-5x5-2", "alone-median-5x5-8", "oidn-direct", WINNERS[0]],
        ),
        (
            "adaptive-highlight",
            "Legacy highlight",
            ["raw", "alone-gmon-5", "spatial-direct", WINNERS[1], "spatial-gmon-5"],
        ),
        (
            "smooth",
            "Smooth interior",
            ["raw", "alone-gmon-5", "oidn-direct", WINNERS[0], "oidn-gmon-5"],
        ),
    ]
    labels = {
        "ref": "Reference A",
        "raw": "Raw",
        "alone-median-5x5-2": "Cap 5×5, 2×",
        "alone-median-5x5-8": "Cap 5×5, 8×",
        "alone-gmon-5": "G-MoN",
        "oidn-direct": "OIDN",
        "spatial-direct": "Spatial",
        WINNERS[0]: "3×3 cap + OIDN",
        WINNERS[1]: "5×5 cap + spatial",
        "spatial-gmon-5": "G-MoN + spatial",
        "oidn-gmon-5": "G-MoN + OIDN",
    }
    fig, axes = plt.subplots(
        6, 6, figsize=(13.2, 8.6), gridspec_kw={"height_ratios": [0.42, 1, 0.42, 1, 0.42, 1]}
    )
    fig.subplots_adjust(left=0.02, right=0.99, top=0.955, bottom=0.065, wspace=0.07, hspace=0.22)
    for rid, (key, title, methods) in enumerate(rows):
        s = sites[key]
        info = cases[s["case"]]
        with np.load(info["references"]["A"]["path"]) as f:
            ref = f["beauty"]
        j, i = s["y"], s["x"]
        top, left = max(0, min(216, j - 20)), max(0, min(216, i - 20))
        s.update(left=left, top=top, side=40, methods=methods)
        for ax in axes[rid * 2, :]:
            ax.set_axis_off()
        ax = axes[rid * 2, 0]
        ax.text(
            0,
            0.68,
            title + "    /    " + s["case"] + f"    ·    ({i}, {j})",
            fontsize=12,
            fontweight="bold",
            transform=ax.transAxes,
        )
        with np.load(artifact / s["case"] / "arrays.npz") as z:
            for ax, name in zip(axes[2 * rid + 1], ["ref", *methods]):
                x = ref if name == "ref" else z[name]
                ax.imshow(
                    display(x[top : top + 40, left : left + 40].astype(float)),
                    interpolation="nearest",
                )
                ax.scatter(
                    [i - left],
                    [j - top],
                    facecolors="none",
                    edgecolors="#fcbe51",
                    s=125,
                    linewidths=1,
                )
                ax.set_title(labels[name], fontsize=10, pad=5)
                ax.set_axis_off()
                value = float(x[j, i].astype(float) @ LUMA)
                ax.text(0.5, -0.13, f"{value:.5f}", ha="center", fontsize=9, transform=ax.transAxes)
    fig.suptitle(
        "Where the estimates lose light", fontsize=16, fontweight="bold", x=0.02, ha="left"
    )
    fig.text(
        0.02,
        0.01,
        "Circles mark the scored pixel. Numbers show linear luminance. Each 40 × 40 crop uses the same unit exposure and display transform.",
        fontsize=10,
    )
    save(
        fig,
        report,
        "failure-crops",
        manifest,
        crops=sites,
        display="Unit exposure, x/(1+x), standard sRGB",
    )


def contributions(plan, artifact, report, sites, manifest):
    """Trace the displayed pixel's brightness back to individual sample contributions."""
    cfg = plan["config"]
    stack = np.full((8, 9, 9, 3), 0.04, np.float32)
    stack[0, 4, 4] = 4.52
    stable = np.full_like(stack, 0.04)
    stable[:, 4, 4] = 0.6
    inputs = [("One bright sample", stack, 4, 4), ("Consistently bright", stable, 4, 4)]
    for label, key in (("Glossy outlier", "spike"), ("Genuine highlight", "adaptive-highlight")):
        site = sites[key]
        info = next(t for t in plan["cases"] if t["case"] == site["case"])
        with np.load(info["input_path"]) as f:
            inputs.append((label, f["samples"], site["y"], site["x"]))
    rows = []
    series = [
        "raw",
        "clamp-16",
        "attenuate-0.25",
        "median-3x3-8",
        "median-5x5-8",
        "fixed-4",
        "gmon-5",
    ]
    labels = ["Mean", "Clamp 16×", "Attenuate ¼", "3×3 cap 8×", "5×5 cap 8×", "Fixed 4", "G-MoN 5"]
    fig, axes = plt.subplots(
        2, 4, figsize=(12.5, 5.6), layout="constrained", gridspec_kw={"height_ratios": [1, 1.6]}
    )
    fig.suptitle(
        "The same mean can hide very different sample contributions",
        fontsize=15,
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    for j, (label, samples, y, x) in enumerate(inputs):
        raw = samples.mean(axis=0, dtype=float).astype(np.float32)
        lum, _, fire = luminance_statistics(samples, 0.01)
        values = {"raw": raw}
        for spec in grid(cfg, 8):
            values[spec[0]] = preprocess(cfg, spec, samples, raw, lum, fire)
        src = "synthetic" if j < 2 else sites[("spike", "adaptive-highlight")[j - 2]]["case"]
        ref = None if j < 2 else sites[("spike", "adaptive-highlight")[j - 2]]["reference_luma"]
        r = dict(
            example=label,
            case=src,
            x=x,
            y=y,
            reference_luma=ref,
            firefly_score=fire[y, x],
            **{f"sample_{i}": v for i, v in enumerate(lum[:, y, x])},
        )
        for name, image in values.items():
            r[name] = image[y, x].astype(float) @ LUMA
        rows.append(r)
        top, bot = axes[:, j]
        top.bar(range(1, 9), lum[:, y, x], color=BLUE)
        top.set_xticks(range(1, 9))
        top.set_title(label, loc="left", fontsize=11)
        top.grid(axis="y", color="#e4ecee")
        if j == 0:
            top.set_ylabel("Sample luminance")
        if j < 2:
            top.set_ylim(0, 4.9)
        v = [r[name] for name in series]
        yy = np.arange(len(series))[::-1]
        bot.barh(yy, v, color=[BLUE] + [GREEN] * 6, height=0.54)
        bot.set_yticks(yy, labels if j == 0 else [])
        bot.tick_params(axis="y", length=0)
        for i, b in zip(yy, v):
            bot.text(b + 0.01 * max(v), i, f"{b:.3f}", fontsize=8.5, va="center")
        bot.set_xlim(0, max(v + [0.60 if j < 2 else ref]) * 1.33)
        bot.set_xlabel("Estimated luminance")
        if ref is not None:
            bot.axvline(ref, ls="--", lw=1.2, c=AMBER)
    fig.supxlabel(
        "Two controlled inputs (left) and two legacy glossy pixels (right).  Dashed lines mark reference A.  All estimates precede denoising.",
        fontsize=9,
    )
    write_csv(report / "sample-contributions.csv", rows)
    save(
        fig,
        report,
        "sample-contributions",
        manifest,
        source="sample-contributions.csv",
        sites=sites,
    )


def main(run):
    """Reproduce the plots and crop selections from a verified preprocessing run."""
    artifact, report = paths(run)
    plan, sel, checks = (read_json(report / f"{x}.json") for x in ("run", "selection", "analysis"))
    require_hash(report / "timing.csv", checks["score_hashes"]["timing.csv"])
    assert WINNERS == [sel["choices"][m]["overall"] for m in ("oidn", "1k-spatial")]
    manifest = {}
    summary_plots(report, sel, manifest)
    sites = crop_sites(plan, artifact, report, checks)
    crops(plan, artifact, report, sites, manifest)
    contributions(plan, artifact, report, sites, manifest)
    write_json(
        report / "figures.json",
        dict(
            run=run,
            source=sha256(Path(__file__)),
            matplotlib=matplotlib.__version__,
            figures=manifest,
            diagnostics={
                p.name: sha256(p)
                for p in [
                    report / (name + ".csv")
                    for name in (
                        "preprocessing-support",
                        "adaptive-trimming",
                        "sample-contributions",
                    )
                ]
            },
        ),
    )
    print("Figures", list(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    main(parser.parse_args().run_id)
