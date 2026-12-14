"""Render E03 tables and numeric image arrays with fixed scales and deterministic crops."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.weights import LUMA

from .maps import rgb2
from .run import paths
from .score import Cache, read_table, references

INK = "#1b334a"
TEAL = "#00776c"
RUST = "#bd542c"
BLUE = "#365897"
GOLD = "#b47e11"
PALETTE = [INK, TEAL, RUST, BLUE, GOLD, "#974a8f", "#509db5", "#5b6e29", "#77402c"]
ORDER = [
    "frozen-3",
    "frozen-8",
    "frozen-8-alt",
    "uniform-3",
    "uniform-8",
    "spatial-2",
    "spatial-8",
    "oidn-3",
    "oidn-8",
]
LABELS = [
    "Frozen · 3",
    "Frozen · 8",
    "Frozen · 8 alt",
    "Uniform · 3",
    "Uniform · 8",
    "Spatial · 2",
    "Spatial · 8",
    "OIDN · 3",
    "OIDN · 8",
]
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#b8c4ce",
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 150,
    }
)


def save(fig, root, name, meta, **kwargs):
    """Write the plot and add its source information to the figure index."""
    path = root / "figures" / (name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending.png")
    fig.savefig(temp, bbox_inches="tight", pad_inches=0.16)
    temp.replace(path)
    meta.append(dict(path=path.as_posix(), sha256=sha256(path), **kwargs))
    plt.close(fig)


def gridplot(ax, values, names, cols, norm=None, cmap="RdBu", fmt=".2f", fs=9):
    """Draw an annotated grid using the supplied shared color scale."""
    im = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)
    for (y, x), val in np.ndenumerate(values):
        shade = im.cmap(im.norm(val))
        color = INK if np.dot(shade[:3], [0.21, 0.72, 0.07]) > 0.58 else "white"
        ax.text(x, y, format(val, fmt), color=color, ha="center", va="center", fontsize=fs)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def diverge(x):
    """Center the color range at zero with symmetric limits."""
    vmax = max(abs(np.asarray(x)).max(), 1e-10)
    return TwoSlopeNorm(0, -vmax, vmax)


def heatmaps(rep, meta):
    """Plot the separate weighting and conditioning strength axes."""
    data = {
        (r["setting"], float(r["alpha_w"]), float(r["alpha_c"])): r
        for r in read_table(rep / "strength-grid.csv")
        if r["family"] == r["spp"] == "all"
        and r["split"] == "development"
        and r["reference"] == "A"
    }
    vals = [0, 0.25, 0.5, 0.75, 0.9]
    models = ORDER[3:7]
    for metric, scale, title in (
        ("q", 1, "Relative RGB RMSE"),
        ("interaction", 1000, "Interaction in q × 1,000"),
        ("rgb_rmse", 1000, "Linear RGB RMSE × 1,000"),
        ("dim_rmse", 1000, "Dim RMSE × 1,000"),
        ("highlight_rmse", 1000, "Highlight RMSE × 1,000"),
        ("bright_outliers", 1, "Bright errors per image"),
    ):
        panels = np.array(
            [[[float(data[s, w, c][metric]) * scale for c in vals] for w in vals] for s in models]
        )
        norm = (
            diverge(panels)
            if metric == "interaction"
            else matplotlib.colors.Normalize(panels.min(), panels.max())
        )
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), layout="constrained")
        fig.suptitle(title + "   /   Development A", weight="bold", size=16)
        for ax, arr, label, sid in zip(axes.flat, panels, LABELS[3:7], models):
            ax.set_title(label + " calls", pad=8)
            gridplot(
                ax,
                arr,
                vals,
                vals,
                norm,
                "RdBu_r" if metric == "interaction" else "viridis_r",
                ".4f" if metric == "q" else ".2f",
            )
            ax.set_xlabel("Conditioning strength  αC")
            ax.set_ylabel("Solver strength  αW")
            for i, w in enumerate(vals):
                for j, c in enumerate(vals):
                    if data[sid, w, c]["locked"] == "True":
                        ax.add_patch(
                            plt.Rectangle(
                                (j - 0.47, i - 0.47),
                                0.94,
                                0.94,
                                fill=False,
                                linewidth=2,
                                edgecolor="#ff914d",
                            )
                        )
        fig.supxlabel(
            "Orange outline marks the development q selection. Each panel uses the same color scale.",
            size=10,
        )
        save(
            fig,
            rep,
            "strength-" + metric,
            meta,
            source="strength-grid.csv",
            split="development",
            reference="A",
        )


def table(path, section, metric="q", ref="A"):
    """Select one section, metric and scoring reference for plotting."""
    return {
        (r["split"], r["setting"], r["control"]): float(r[metric])
        for r in read_table(path)
        if r["section"] == section
        and r["family"] == "all"
        and r["spp"] == "all"
        and r["reference"] == ref
    }


def gains_plot(root, q, sels, meta):
    """Compare gains on development and legacy observations."""
    controls = [
        "dark-deficit",
        "ess",
        "disagreement",
        "firefly-times-disagreement",
        "split-advantage",
        "centered",
        "one-sided",
        "lock",
    ]
    labels = ["Deficit", "ESS", "Disagree", "F × G", "Split (+2)", "Sparse C", "Sparse O", "Locked"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.2), layout="constrained")
    data = []
    for split in ("development", "legacy"):
        for base in ("scalar", "firefly"):
            matrix = []
            for sid in ORDER:
                old = q[split, sid, base]
                names = [
                    sels[sid]["winner"]
                    if c == "lock"
                    else sels[sid]["sparse_rank"][c][0]
                    if c in ("centered", "one-sided")
                    else c
                    for c in controls
                ]
                matrix.append([100 * (1 - q[split, sid, m] / old) for m in names])
            data.append(matrix)
    for ax, arr, label in zip(
        axes.flat,
        data,
        [
            "Development vs scalar",
            "Development vs firefly",
            "Legacy vs scalar",
            "Legacy vs firefly",
        ],
    ):
        gridplot(ax, np.asarray(arr), LABELS, labels, diverge(data), fmt="+.1f", fs=9)
        ax.set_title(label, pad=12)
    fig.suptitle("Paired gain in relative RGB RMSE (%)", weight="bold", size=17)
    fig.supxlabel(
        "Blue favors the candidate. Sparse thresholds and the last column were chosen on development A. Split costs two extra calls.",
        size=11,
    )
    save(fig, root, "gains", meta, source="summary.csv", reference="A")


def curves(root, q, meta):
    """Show changes across budgets and estimator controls."""
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 9), layout="constrained")
    ps = [1, 5, 10, 25]
    for ax, sid, title in zip(axes.flat, ORDER, LABELS):
        for direction, col in zip(("centered", "one-sided", "mean"), (BLUE, RUST, TEAL)):
            for split, line in (("development", "--"), ("legacy", "-")):
                base = q[split, sid, "scalar"]
                ax.plot(
                    ps,
                    [100 * (1 - q[split, sid, f"sparse-{direction}-{p}"] / base) for p in ps],
                    marker="o",
                    ms=4,
                    color=col,
                    linestyle=line,
                )
        ax.axhline(0, color=INK, lw=0.7)
        ax.grid(axis="y", color="#e5e9f0")
        ax.set_xticks(ps)
        ax.set_title(title + " calls")
    fig.suptitle("Sparse penalty gain over scalar (%)", size=16, weight="bold")
    fig.supxlabel(
        "Target active fraction (%)    ·    Blue centered    /    Orange one-sided    /    Green matched mean    ·    Dashed development, solid legacy",
        size=10,
    )
    save(fig, root, "sparse", meta, source="summary.csv", reference="A")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, split in zip(axes, ("development", "legacy")):
        for color, group, model in zip(
            PALETTE[1:],
            (
                ("frozen-3", "frozen-8"),
                ("uniform-3", "uniform-8"),
                ("spatial-2", "spatial-8"),
                ("oidn-3", "oidn-8"),
            ),
            ("Frozen", "Uniform", "Spatial", "OIDN"),
        ):
            for control, marker, linestyle in (
                ("scalar", "o", "--"),
                ("firefly", "s", "-"),
                ("split-advantage", "X", ""),
            ):
                points = []
                for sid in group:
                    k = int(sid.split("-")[1])
                    if control == "split-advantage":
                        points.append((k + 2, q[split, sid, control]))
                    else:
                        points.extend(
                            [
                                (k, q[split, sid, control]),
                                (k + 2, q[split, sid, control + "-plus2"]),
                            ]
                        )
                xs, ys = zip(*points)
                ax.plot(
                    xs,
                    ys,
                    c=color,
                    ms=7,
                    marker=marker,
                    linestyle=linestyle,
                    label=model if control == "split-advantage" else None,
                )
        ax.set_title(split.title() + " A")
        ax.set_ylabel("Mean relative RGB RMSE")
        ax.set_xlabel("Forward calls including both split halves")
        ax.set_xticks([2, 3, 4, 5, 8, 10])
        ax.grid(color="#e5e9f0")
        ax.legend(ncol=2, fontsize=9)
    fig.suptitle("Split advantage at the same call budget", size=16, weight="bold")
    fig.supxlabel(
        "× split advantage     /     ○ scalar     /     □ firefly      ·      Main centers only. Connected points may use different ρ.",
        size=10,
    )
    save(fig, root, "quality-calls", meta, source="summary.csv", reference="A")


def dim_plot(root, sels, meta):
    """Plot dim-region effects for the selected settings."""
    region = {
        (r["split"], r["setting"], r["control"]): r
        for r in read_table(root / "regions-summary.csv")
        if r["reference"] == "A" and r["spp"] == "all"
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.4), layout="constrained", sharey=True, sharex=True
    )
    modes = [
        "firefly",
        "dark-deficit",
        "ess",
        "disagreement",
        "firefly-times-disagreement",
        "split-advantage",
        "lock",
    ]
    for split, ax in zip(("development", "legacy"), axes):
        for m, c, mark in zip(modes, PALETTE, ("s", "v", "^", "D", "P", "X", "o")):
            xs, ys = [], []
            for sid in ORDER:
                r = region[split, sid, sels[sid]["winner"] if m == "lock" else m]
                old = region[split, sid, "scalar"]
                xs.append(1e4 * (float(r["dark_positive_mean"]) - float(old["dark_positive_mean"])))
                ys.append(100 * (float(r["dim_rmse"]) / float(old["dim_rmse"]) - 1))
            ax.scatter(
                xs,
                ys,
                label=m.replace("firefly-times-disagreement", "F × G"),
                color=c,
                marker=mark,
                s=48 if m != "lock" else 105,
                alpha=0.8,
                facecolors="none" if m == "lock" else c,
            )
        ax.axhline(0, color=INK, lw=0.7)
        ax.axvline(0, color=INK, lw=0.7)
        ax.grid(color="#e5e9f0")
        ax.set_title(split.title() + " A")
        ax.set_xlabel("Change in positive error on dark pixels × 10,000")
    axes[0].set_ylabel("Change in dim RMSE (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=7, fontsize=9)
    fig.suptitle("Dim error and false brightening relative to scalar", weight="bold", size=15)
    save(fig, root, "dim-dark", meta, source="regions-summary.csv", reference="A")


def conditioning_plot(rep, meta):
    """Compare noise conditioning under matched solver settings."""
    q = table(rep / "summary.csv", "conditioning")
    picks = [0, 1, 3, 4, 5, 6]
    variants = ["inverse", "inverse-equal", "positive", "positive-equal", "positive-shuffle-mean"]
    names = ["Inverse", "Inverse, rescaled", "Positive", "Positive, rescaled", "Positive, shuffled"]
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.6), sharex=True, layout="constrained")
    for j, split in enumerate(("development", "legacy")):
        for i, solver in enumerate(("direct", "scalar", "firefly")):
            ax = axes[j, i]
            for idx, (name, label, color) in enumerate(zip(variants, names, PALETTE[1:])):
                effects = [
                    100
                    * (
                        1
                        - q[split, ORDER[n], name + "_" + solver]
                        / q[split, ORDER[n], "uniform_" + solver]
                    )
                    for n in picks
                ]
                ax.scatter(
                    effects,
                    np.arange(6) + 0.13 * (idx - 2),
                    marker=["o", "s", "^", "D", "X"][idx],
                    s=31,
                    color=color,
                    label=label,
                )
            if i == 0:
                ax.set_yticks(range(6), [LABELS[n] for n in picks])
            else:
                ax.set_yticks(range(6), [""] * 6)
            ax.invert_yaxis()
            ax.axvline(0, lw=1, color=INK)
            ax.grid(axis="y", color="#e4e9ee")
            ax.set_title(split.title() + " · " + ["one pass", "scalar", "firefly"][i])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="outside lower center")
    fig.suptitle(
        "Conditioning gain over uniform input at fixed weights and solver (%)",
        weight="bold",
        size=15,
    )
    fig.supxlabel(
        "Positive favors changing C. Shuffles show five-seed means. One-pass values repeat across K.",
        size=10,
    )
    save(fig, rep, "conditioning", meta, source="summary.csv", reference="A")


def display(image):
    """Map linear radiance to display RGB for panels only."""
    x = np.maximum(image, 0) * 4.0
    v = x / (1 + x)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def panels(art, rep, plan, meta):
    """Resolve archived arrays and render the same scene crops across methods."""
    sid = "spatial-8"
    samples = []
    for case in ("glossy-held/08spp-r1", "rooms-held/08spp-r1"):
        e = next(r for r in plan["cases"] if r["case"] == case)
        target = references(e)["A"]
        with np.load(e["input_path"]) as src:
            y = src["beauty"]
        center = np.unravel_index(np.argmax((y - target) @ LUMA), y.shape[:2])
        a, b = (int(np.clip(x - 32, 0, 192)) for x in center)
        crop = np.s_[a : a + 64, b : b + 64]
        folder = art / "estimators" / case
        rec = read_json(folder / "record.json")
        rows = {
            r["control"]: r
            for r in rec["rows"]
            if r["section"] == "estimators" and r["setting"] == sid
        }
        names = [
            "raw",
            "reference",
            "scalar",
            "firefly",
            "pooled-relative",
            "dark-deficit",
            "ess",
            "disagreement",
            "firefly-times-disagreement",
            "split-advantage",
            "sparse-one-sided-10",
        ]
        labels = [
            "Raw",
            "Reference A",
            "Scalar",
            "Firefly",
            "Pooled",
            "Deficit",
            "ESS",
            "Disagree",
            "F × G",
            "Split",
            "Sparse 10%",
        ]
        fig, axes = plt.subplots(3, len(names), figsize=(17, 5.4), layout="constrained")
        with Cache(folder / "arrays.npz") as z:
            for i, (name, label) in enumerate(zip(names, labels)):
                x = y if i == 0 else target if i == 1 else z[rows[name]["pid"]]
                axes[0, i].imshow(display(x))
                axes[0, i].add_patch(plt.Rectangle((b, a), 64, 64, fill=False, ec="#fcad51", lw=1))
                axes[0, i].set_title(label, size=11)
                axes[1, i].imshow(display(x[crop]), interpolation="nearest")
                if i >= 2:
                    axes[2, i].imshow(
                        z[rows[name]["wid"]][crop] / 0.75,
                        cmap="RdBu_r",
                        vmin=0.1,
                        vmax=1.9,
                        interpolation="nearest",
                    )
                else:
                    axes[2, i].text(
                        0.5,
                        0.5,
                        ["Weight / ρ", "0.1    1    1.9"][i],
                        ha="center",
                        va="center",
                        size=12,
                    )
                for ax in axes[:, i]:
                    ax.axis("off")
            d = z[rows["direct"]["pid"]]
            shown = {
                key: z[rows[key]["wid"]] / 0.75
                for key in ("firefly", "disagreement", "split-advantage")
            }
            dim_images = [y, target, d] + [
                z[rows[k]["pid"]]
                for k in ("scalar", "firefly", "pooled-relative", "dark-deficit", "split-advantage")
            ]
        fig.suptitle(
            f"{e['family'].title()}   /   Spatial FFDNet, K = 8, ρ = 0.75", weight="bold", size=16
        )
        fig.supxlabel(
            f"8 spp, repeat 1    ·    Same 64 × 64 crop at x = {b}, y = {a}    ·    Fixed 4× exposure    ·    Blue below ρ, red above ρ",
            size=11,
        )
        save(
            fig,
            rep / "estimators",
            "maps-" + e["family"],
            meta,
            case=case,
            setting=sid,
            xywh=[b, a, 64, 64],
            exposure=4,
            candidates=names,
            reference="A",
            crop="maximum raw positive error",
        )
        luminance = target @ LUMA
        errors = [(x - target) @ LUMA for x in dim_images]
        harm = np.abs(errors[4]) - np.abs(errors[3])
        center = np.unravel_index(
            np.argmax(np.where(luminance <= np.quantile(luminance, 0.25), harm, -np.inf)),
            harm.shape,
        )
        a, b = (int(np.clip(x - 32, 0, 192)) for x in center)
        crop = np.s_[a : a + 64, b : b + 64]
        fig, axes = plt.subplots(2, 8, figsize=(15, 4.7), layout="constrained")
        labels = [
            "Raw",
            "Reference A",
            "One pass",
            "Scalar",
            "Firefly",
            "Pooled",
            "Deficit",
            "Split",
        ]
        for i, label in enumerate(labels):
            axes[0, i].imshow(display(dim_images[i][crop]), interpolation="nearest")
            axes[0, i].set_title(label)
            axes[1, i].imshow(
                errors[i][crop], cmap="RdBu_r", vmin=-0.005, vmax=0.005, interpolation="nearest"
            )
            for ax in axes[:, i]:
                ax.axis("off")
        fig.suptitle(
            f"{e['family'].title()}   /   Largest dim-pixel regression of firefly against scalar",
            weight="bold",
            size=15,
        )
        fig.supxlabel(
            f"Spatial FFDNet, K = 8    ·    64 × 64 crop at x = {b}, y = {a}    ·    4× exposure    ·    Signed luminance error from −0.005 (blue) to +0.005 (red)",
            size=10,
        )
        save(
            fig,
            rep / "estimators",
            "dim-" + e["family"],
            meta,
            case=case,
            setting=sid,
            xywh=[b, a, 64, 64],
            exposure=4,
            reference="A",
            crop="maximum increase in absolute luminance error within dim, firefly vs scalar",
        )
        folder = art / "oracle" / case
        rec = read_json(folder / "record.json")
        orows = {
            r["control"]: r
            for r in rec["rows"]
            if r["setting"] == sid and r["map_reference"] == "B"
        }
        with Cache(folder / "arrays.npz") as z:
            for key in ("raw-error", "advantage"):
                shown[key] = z[orows[key]["wid"]] / 0.75
        samples.append((e["family"], np.sqrt(rgb2(y, target)), np.sqrt(rgb2(d, target)), shown))
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.7), layout="constrained")
    for j, (fam, risk, d_err, maps) in enumerate(samples):
        for i, (name, w) in enumerate(maps.items()):
            ax = axes[j, i]
            im = ax.hexbin(
                np.log10(np.maximum(risk.ravel(), 1e-6)),
                w.ravel(),
                gridsize=50,
                bins="log",
                cmap="viridis",
                extent=(-6, 1, 0.1, 1.9),
                mincnt=1,
            )
            ax.axhline(1, lw=0.6, color=RUST)
            ax.set_xticks([-6, -4, -2, 0])
            ax.set_ylim(0.1, 1.9)
            if j == 0:
                ax.set_title(
                    ["Firefly", "Disagreement", "Split", "Oracle error", "Oracle advantage"][i]
                )
            if i == 0:
                ax.set_ylabel(fam.title() + "  ·  W / ρ")
    fig.suptitle("Raw pixel error and solver weight", weight="bold", size=16)
    fig.supxlabel(
        "log₁₀ raw RGB RMSE against A    ·    Spatial FFDNet, 8 spp    ·    Oracle maps use B    ·    Brighter bins contain more pixels",
        size=10,
    )
    save(
        fig,
        rep / "oracle",
        "error-weight",
        meta,
        setting=sid,
        uses_reference=True,
        scored="A",
        constructed="B",
    )
    fig, axes = plt.subplots(
        2, 4, figsize=(13.6, 6.1), layout="constrained", sharex=True, sharey=True
    )
    for j, (fam, risk, d_err, maps) in enumerate(samples):
        ids = np.random.default_rng(74003).choice(risk.size, 8192, replace=False)
        diff = (risk - d_err).ravel()[ids]
        for i, key in enumerate(("firefly", "disagreement", "split-advantage", "advantage")):
            ax = axes[j, i]
            ax.scatter(diff, maps[key].ravel()[ids], s=3, c=TEAL, alpha=0.16, linewidths=0)
            ax.axhline(1, lw=0.8, color=RUST)
            ax.axvline(0, lw=0.8, color=INK)
            ax.set_xscale("symlog", linthresh=0.0005)
            if j == 0:
                ax.set_title(["Firefly", "Disagreement", "Split", "Oracle advantage"][i])
            if i == 0:
                ax.set_ylabel(fam.title() + "  ·  W / ρ")
    fig.suptitle(
        "Does a larger weight identify pixels where one pass helps?", weight="bold", size=15
    )
    fig.supxlabel(
        "Raw minus one-pass pixel RGB RMSE against A   ·   Positive favors denoising   ·   Oracle built from B",
        size=11,
    )
    save(
        fig,
        rep / "oracle",
        "advantage-scatter",
        meta,
        setting=sid,
        uses_reference=True,
        scored="A",
        constructed="B",
        pixels_per_panel=8192,
        seed=74003,
    )
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8), layout="constrained")
    for j, (fam, _, _, maps) in enumerate(samples):
        for i, (name, w) in enumerate(maps.items()):
            axes[j, i].imshow(w, cmap="RdBu_r", vmin=0.1, vmax=1.9)
            axes[j, i].set_title(
                (fam.title() + " · " if not i else "")
                + ["Firefly", "Disagreement", "Split", "Oracle error", "Oracle advantage"][i]
            )
            axes[j, i].axis("off")
    fig.suptitle("Spatial FFDNet   /   Solver weights at eight calls", size=16, weight="bold")
    fig.supxlabel(
        "First legacy repeat, 8 spp. Oracles use B. Blue to red spans 0.1ρ to 1.9ρ.", size=11
    )
    # Keep target-derived weights under the oracle directory and identify the reference used to
    # construct them in the figure metadata.
    save(fig, rep / "oracle", "weights", meta, setting=sid, uses_reference=True, constructed="B")


def oracle_plot(rep, meta):
    """Separate reference-assisted comparisons from deployable map results."""
    rows = read_table(rep / "oracle/gains.csv")
    values = {
        (r["reference"], r["setting"], r["control"]): float(r["gain_pct_q"])
        for r in rows
        if r["family"] == r["spp"] == "all" and r["baseline"] == "firefly"
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    controls = [
        "scalar",
        "raw-error",
        "advantage",
        "rank-raw-error",
        "rank-advantage",
        "reverse-advantage",
    ]
    data = np.array(
        [
            [[values[ref, sid, control] for control in controls] for sid in ORDER]
            for ref in ("A", "B")
        ]
    )
    for ax, arr, title in zip(axes, data, ("Build on B, score on A", "Build on A, score on B")):
        gridplot(
            ax,
            arr,
            LABELS,
            ["Scalar", "Error", "Adv.", "Rank E", "Rank A", "Rev. A"],
            diverge(data),
            fmt="+.1f",
        )
        ax.set_title(title, pad=12)
    fig.suptitle("Cross-reference q gain over firefly (%)", weight="bold", size=16)
    fig.supxlabel(
        "Legacy only. Rank E and Rank A reuse the firefly histogram. Rev. A reverses the advantage ordering.",
        size=11,
    )
    save(
        fig, rep / "oracle", "cross-reference", meta, source="oracle/gains.csv", uses_reference=True
    )


def main():
    """Regenerate the permitted figures for the current report and preview status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    art, rep = paths(args.run_id)
    plan = read_json(rep / "run.json")
    meta = []
    heatmaps(rep, meta)
    if not read_json(rep / "audit.json")["preview"]:
        root = rep / "estimators"
        q = table(root / "summary.csv", "estimators")
        sels = read_json(root / "selection.json")["settings"]
        gains_plot(root, q, sels, meta)
        curves(root, q, meta)
        dim_plot(root, sels, meta)
        conditioning_plot(rep, meta)
        panels(art, rep, plan, meta)
        oracle_plot(rep, meta)
    write_json(
        rep / "figures.json",
        dict(source_sha256=sha256(Path(__file__)), matplotlib=matplotlib.__version__, figures=meta),
    )


if __name__ == "__main__":
    main()
