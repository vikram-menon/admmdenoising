"""Descriptive E07 curves from published parent or aggregate points."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .plan import OUT, C, sha256, write_json
from .stats import frontier

COLORS = {
    "none": "#536171",
    "optix": "#007868",
    "oidn": "#385bc5",
    "frozen": "#bb5600",
    "1k-spatial": "#932a70",
    "drunet": "#008ab6",
    "bm3d": "#6553a1",
}
NAMES = {
    "none": "Raw",
    "optix": "OptiX",
    "oidn": "OIDN",
    "frozen": "Frozen FFDNet",
    "1k-spatial": "Spatial 1k",
    "drunet": "DRUNet",
    "bm3d": "BM3D",
}
INK = "#172b40"
SYMBOLS = {"raw": "o", "single": "D", "scalar": "s", "firefly": "^", "pooled": "^"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": "#41546b",
        "ytick.color": "#41546b",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bdc8d2",
        "font.size": 10,
    }
)


def records(p):
    """Read all rows of a published measurement table."""
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(folder):
    """Group measured time and quality points by scene and summary scope."""
    data = defaultdict(list)
    for name in ("summary", "quality"):
        for r in records(folder / (name + ".csv")):
            if r["reference"] != "mean":
                continue
            for k in ("total_s", "rgb_rmse"):
                r[k] = float(r[k])
            r["spp"] = int(r["spp"])
            data[r["parent"]].append(r)
    return data


def curve(ax, rows, large=False):
    """Plot available methods and connect the efficient time-error tradeoffs."""
    f = frontier(rows)
    # Order efficient points by time before joining them so
    # the plotted frontier follows increasing compute budgets.
    front = sorted((r for r in rows if r["key"] in f), key=lambda a: a["total_s"])
    ax.plot(
        [x["total_s"] for x in front],
        [x["rgb_rmse"] for x in front],
        color="#092a37",
        linestyle=(0, (4, 3)),
        lw=1.7 if large else 1.2,
        zorder=1,
    )
    series = defaultdict(list)
    for r in rows:
        series[r["alias"]].append(r)
    for values in series.values():
        a = sorted(values, key=lambda r: r["spp"])
        m = a[0]["model"]
        s = a[0]["solver"]
        color = COLORS[m]
        x = [r["total_s"] for r in a]
        y = [r["rgb_rmse"] for r in a]
        ax.plot(
            x,
            y,
            lw=(1.4 if large else 0.9),
            alpha=0.6 if s != "raw" else 0.9,
            color=color,
            zorder=2,
        )
        for r in a:
            face = "white" if s != "raw" and r["spp"] == 8 else color
            ax.scatter(
                r["total_s"],
                r["rgb_rmse"],
                color=face,
                marker=SYMBOLS[s],
                edgecolor=color,
                s=72 if large else 28,
                linewidths=1.7 if large else 1.15,
                zorder=3,
            )
            if s == "raw" and (large or r["spp"] in (8, 256)):
                offset = (5, 4)
                if not large and r["parent"] == "indirect-mezzanine" and r["spp"] == 256:
                    offset = (-20, -7)
                ax.annotate(
                    str(r["spp"]),
                    (r["total_s"], r["rgb_rmse"]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=10 if large else 8,
                    color=color,
                )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis, field in [(ax.xaxis, "total_s"), (ax.yaxis, "rgb_rmse")]:
        values = [r[field] for r in rows]
        n = (7 if large else 5) if field == "total_s" else (6 if large else 4)
        lo, hi = min(values), max(values)
        ticks0 = [
            m * 10.0**e
            for e in range(-7, 4)
            for m in (1, 2, 5)
            if lo * 0.98 <= m * 10.0**e <= hi * 1.02
        ]
        if len(ticks0) < 3:
            ticks0 = np.geomspace(lo, hi, n)
        elif len(ticks0) > n + 1:
            ticks0 = ticks0[::2]
        axis.set_ticks(ticks0)
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.margins(x=0.09, y=0.13)
    ax.grid(True, color="#dee5ec", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=10 if large else 8.5)


def legend(fig, top):
    """Build separate legend entries for model families and solver variants."""
    models = [Line2D([0], [0], color=c, lw=3, label=NAMES[k]) for k, c in COLORS.items()]
    symbols = [
        Line2D(
            [0],
            [0],
            linestyle="",
            marker=m,
            markeredgecolor=INK,
            markerfacecolor=face,
            markersize=7,
            label=n,
        )
        for m, n, face in [
            ("D", "Single", INK),
            ("s", "Scalar", INK),
            ("^", "Firefly or pooled", INK),
            ("o", "8 spp denoised", "white"),
            ("o", "32 spp denoised", INK),
        ]
    ]
    symbols.append(Line2D([0], [0], color=INK, ls="--", label="Measured frontier"))
    for items, h in ((models, top), (symbols, top - 0.035)):
        fig.legend(
            handles=items,
            ncol=len(items),
            frameon=False,
            bbox_to_anchor=(0.5, h),
            loc="upper center",
            handlelength=1.6,
            columnspacing=1.65,
            fontsize=9.5,
        )


def write(fig, p):
    """Save to a pending PNG before replacing the published figure."""
    tmp = p.with_suffix(".pending.png")
    fig.savefig(tmp, dpi=170, facecolor="white")
    tmp.replace(p)
    plt.close(fig)


def curves(data, folder):
    """Draw the overall frontier and one comparison per parent scene."""
    fig, ax = plt.subplots(figsize=(12.8, 7.8))
    fig.subplots_adjust(top=0.75, bottom=0.16, left=0.105, right=0.96)
    fig.text(0.05, 0.946, "Reconstruction error versus end-to-end time", fontsize=20, weight="bold")
    fig.text(
        0.05,
        0.9,
        "E07   /   Mean of ten audit scenes   /   256 × 256   /   One Colab T4 with CPU filters",
        fontsize=11,
    )
    legend(fig, 0.869)
    curve(ax, data["ALL"], True)
    ax.set_xlabel("End-to-end seconds per image   ·   log scale", labelpad=10)
    ax.set_ylabel("Linear RGB RMSE   ·   log scale", labelpad=12)
    fig.text(
        0.05,
        0.039,
        "Lower and farther left is better. Lines connect measured points. Raw labels give samples per pixel.",
        fontsize=10,
    )
    write(fig, folder / "quality-time.png")
    fig, axes = plt.subplots(5, 2, figsize=(13.2, 17.4))
    fig.subplots_adjust(top=0.85, bottom=0.073, left=0.09, right=0.97, wspace=0.21, hspace=0.52)
    fig.text(0.052, 0.963, "Quality and time by audit scene", fontsize=21, weight="bold")
    fig.text(
        0.052,
        0.934,
        "256 × 256    /    Three render seeds per point    /    Mean A and B reference    /    Both axes logarithmic",
        fontsize=11,
    )
    legend(fig, 0.92)
    for ax, pid in zip(axes.flat, C["parents"]):
        curve(ax, data[pid])
        ax.set_title(pid, loc="left", fontsize=12, weight="bold", pad=8)
    fig.text(0.018, 0.465, "Linear RGB RMSE", rotation=90, ha="center", fontsize=12)
    fig.text(0.5, 0.038, "End-to-end seconds per image", ha="center", fontsize=12)
    fig.text(
        0.05,
        0.012,
        "Each panel uses its own range. Time takes the median over repetitions, then seeds. Errors average the three seeds.",
        fontsize=10,
    )
    write(fig, folder / "by-scene.png")


def effects(folder):
    """Plot paired normalized effects for the combined sample budgets."""
    all_rows = records(folder / "effects.csv")
    rows = [
        r
        for r in all_rows
        if r["reference"] == "mean" and r["spp"] == "both" and r["metric"] == "q"
    ]
    models = ["frozen", "1k-spatial", "drunet", "bm3d", "optix"]
    key = lambda r: r["candidate"].split("/")[1]
    cols = [
        ("penalty", "Weighted loop vs scalar"),
        ("loop-vs-identical-first", "Loop vs its first call"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    fig.subplots_adjust(top=0.72, bottom=0.25, left=0.155, right=0.97, wspace=0.16)
    fig.text(
        0.045, 0.905, "Where does iteration help on identical inputs?", fontsize=19, weight="bold"
    )
    fig.text(
        0.045,
        0.837,
        "Relative RMSE gain (%)   /   Equal weight per scene and spp   /   95% paired parent bootstrap intervals",
        fontsize=10.8,
    )
    for ax, (contrast, title) in zip(axes, cols):
        ax.set_title(title, loc="left", fontsize=12, pad=13, weight="bold")
        ax.axvline(0, ls="--", lw=1, color="#8191a1")
        ax.set_ylim(-0.6, 4.6)
        ax.grid(axis="x", color="#e4ebef")
        ax.tick_params(length=0, pad=7)
        for r in rows:
            if r["contrast"] != contrast:
                continue
            model = key(r)
            y = 4 - models.index(model)
            scalar = r["candidate"].endswith("scalar")
            delta = (0.15 if scalar else -0.15) if contrast != "penalty" and model != "optix" else 0
            x, lo, hi = [float(r[n]) for n in ("gain_pct", "gain_lo", "gain_hi")]
            ax.hlines(y + delta, lo, hi, lw=2, color=COLORS[model])
            ax.scatter(x, y + delta, marker="s" if scalar else "^", color=COLORS[model], s=58)
        ax.set_yticks(range(5), [NAMES[m] for m in reversed(models)])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel("Gain (%)", labelpad=9)
    axes[0].text(
        0.10,
        0.105,
        "No weighted OptiX arm",
        fontsize=9,
        transform=axes[0].transAxes,
        color="#597085",
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
    )
    fig.text(
        0.048,
        0.06,
        "Positive favors the loop shown. Squares mark scalar weights. Triangles mark firefly or spatial 1k pooled weights. Only OptiX uses K2.",
        fontsize=9.7,
    )
    write(fig, folder / "matched-gains.png")


def render(folder=OUT):
    """Generate the timing plots after checking the intended scene coverage."""
    data = read(folder)
    assert len(data) == 11
    curves(data, folder)
    effects(folder)
    write_json(
        folder / "figures.json",
        {
            name: sha256(folder / name)
            for name in (
                "quality-time.png",
                "by-scene.png",
                "matched-gains.png",
                "quality.csv",
                "summary.csv",
                "effects.csv",
            )
        },
    )


if __name__ == "__main__":
    render()
