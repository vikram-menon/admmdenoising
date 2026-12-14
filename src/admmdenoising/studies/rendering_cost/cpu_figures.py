"""Plot only recorded measurements. Run after the CPU timing process exits."""

import os
from collections import defaultdict
from pathlib import Path

from .cpu_plan import ART, ORIGINAL, OUT, PARENTS, C, read_json, sha256, write_json

os.environ["MPLCONFIGDIR"] = str((ART / "mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from .cpu_analysis import write
from .cpu_verify import rows

INK = "#142639"
MUTED = "#496078"
PAPER = "#ffffff"
GRID = "#dce3e9"
TEAL = "#007a72"
ORANGE = "#c8451d"
PURPLE = "#7458a8"
TYPES = {
    "raw": ("Raw", INK, "o"),
    "oidn": ("OIDN guided", TEAL, "D"),
    "rgb": ("OIDN RGB", "#2098a1", "s"),
    "frozen": ("FFDNet once", "#3157ba", "^"),
    "optix": ("OptiX guided", "#99702c", "P"),
    "scalar": ("Stack scalar", PURPLE, "v"),
    "firefly": ("Firefly", ORANGE, "X"),
    "batched": ("Native scalar", "#b977a7", "p"),
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


def get_summary(base=OUT):
    """Read a host's aggregate measurements from its summary table."""
    import csv

    with (base / "summary.csv").open(encoding="utf8", newline="") as f:
        return {
            r["key"].removeprefix("matched/"): r
            for r in csv.DictReader(f)
            if r["reference"] == "mean"
        }


def typ(k):
    """Extract the method family used to choose a plot style."""
    method = k.split("@")[0].split("/")
    return method[-1] if len(method) > 2 else method[0]


def label(k, spp=True):
    """Build a compact method label with an optional sample budget."""
    stem, s = k.split("@")
    if "/k" in stem:
        name, n, m = stem.split("/")
        base = (
            ("FFD" if name == "frozen" else "OIDN")
            + " "
            + n.upper()
            + " "
            + ({"firefly": "firefly", "scalar": "scalar", "batched": "native scalar"}[m])
        )
    else:
        base = TYPES[typ(k)][0]
    return base + (" · " + s if spp else "")


def header(fig, title, description):
    """Place a consistent title and explanation above the plot."""
    fig.text(0.055, 0.95, title, fontsize=20, fontweight="bold", va="top")
    fig.text(0.055, 0.891, description, color=MUTED, fontsize=10.5, va="top")


def save(fig, name):
    """Write the figure using the shared output resolution and background."""
    fig.savefig(OUT / name, dpi=165, facecolor=PAPER)
    plt.close(fig)


def list_legend(fig, kinds):
    """Create legend entries for the method families shown."""
    proxies = [
        Line2D(
            [],
            [],
            color=TYPES[k][1],
            marker=TYPES[k][2],
            linestyle="none",
            markersize=8,
            label=TYPES[k][0],
        )
        for k in TYPES
        if k in kinds
    ]
    fig.legend(
        handles=proxies,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=min(8, len(proxies)),
        columnspacing=1.15,
        handletextpad=0.18,
        fontsize=9.5,
    )


def axes_points(ax, points, selected=None, small=False):
    """Draw timing and error points on a logarithmic time axis."""
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.85)
    ax.set_axisbelow(True)
    if selected:
        coords = sorted(
            [(float(points[k]["total_s"]), float(points[k]["rgb_rmse"])) for k in selected]
        )
        x, y = zip(*coords)
        ax.plot(x, y, color="#8c9caf", linestyle="--", lw=1.15, zorder=1)
        ax.scatter(
            x, y, s=95 if small else 180, facecolor="none", edgecolor="#4f6576", lw=1.15, zorder=3
        )
    for family in TYPES:
        p = sorted([k for k in points if typ(k) == family], key=lambda k: int(points[k]["spp"]))
        if not p:
            continue
        _, color, style = TYPES[family]
        x = [float(points[k]["total_s"]) for k in p]
        y = [float(points[k]["rgb_rmse"]) for k in p]
        if family in ("raw", "oidn", "frozen", "rgb", "optix"):
            ax.plot(x, y, color=color, alpha=0.48, lw=1.2, zorder=2)
        ax.scatter(
            x,
            y,
            s=29 if small else 66,
            color=color,
            marker=style,
            edgecolor="white",
            lw=0.7,
            zorder=4,
        )
        if family == "raw" and not small:
            for k, xx, yy in zip(p, x, y):
                offset = (-14, -11) if selected and k == "raw@32" else (4, 7)
                ax.annotate(
                    points[k]["spp"],
                    (xx, yy),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8.5,
                )
    ax.margins(x=0.12, y=0.13)
    low, high = ax.get_xlim()
    marks = [a * 10.0**n for n in range(-4, 4) for a in (1, 2, 3, 5, 7) if low < a * 10.0**n < high]
    if len(marks) > 8:
        marks = marks[::2]
    ax.set_xticks(marks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="both", length=0, labelsize=8 if small else 10)
    if not small:
        ax.set_xlabel("End-to-end seconds  ·  log scale", labelpad=10)


def frontier_plot(data, efficient):
    """Highlight methods for which no measured alternative is both faster and better."""
    fig = plt.figure(figsize=(14, 7.6))
    header(
        fig,
        "How much error remains at a given CPU budget?",
        "Means across ten audit parents at 256². Lower and farther left is better. Rings mark the measured frontier. Numbers after · give input spp.",
    )
    ax = fig.add_axes([0.092, 0.195, 0.54, 0.615])
    axes_points(ax, data, efficient)
    for k, dx, dy in (
        ("frozen/k2/firefly@8", -3, -18),
        ("frozen/k8/firefly@8", 0, -18),
        ("frozen/k2/firefly@32", -10, 19),
        ("frozen/k8/firefly@32", 7, -29),
        ("oidn/k2/firefly@8", 0, -19),
    ):
        if k in data:
            row = data[k]
            ax.annotate(
                label(k).replace(" firefly", ""),
                (float(row["total_s"]), float(row["rgb_rmse"])),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                color=ORANGE,
                fontsize=8.4,
                bbox=dict(
                    boxstyle="round,pad=0.1", edgecolor="none", facecolor="white", alpha=0.94
                ),
            )
    ax.set_ylabel("Linear RGB RMSE", labelpad=10)
    text = fig.add_axes([0.68, 0.19, 0.29, 0.615])
    text.set_axis_off()
    text.text(0, 1, "Frontier in time order", fontsize=13, fontweight="bold", va="top")
    for xx, s, ha in (
        (0, "Method · spp", "left"),
        (0.75, "Seconds", "right"),
        (0.99, "RMSE", "right"),
    ):
        text.text(xx, 0.89, s, ha=ha, color=MUTED, fontsize=9)
    for j, k in enumerate(sorted(efficient, key=lambda k: float(data[k]["total_s"]))):
        row = data[k]
        y = 0.82 - j * min(0.079, 0.7 / max(1, len(efficient)))
        text.text(
            0,
            y,
            label(k),
            color=TEAL if typ(k) == "rgb" else TYPES[typ(k)][1],
            fontsize=9.5,
            fontweight="bold",
        )
        text.text(0.75, y, f"{float(row['total_s']):.3f}", ha="right", fontsize=9.5)
        text.text(0.99, y, f"{float(row['rgb_rmse']):.5f}", ha="right", fontsize=9.5)
    n = sum(int(data[k]["step"]) > 1 for k in efficient)
    if len(efficient) <= 4:
        text.text(0, 0.41, "Lowest error within ADMM", fontsize=11, fontweight="bold")
        loops = [k for k in data if int(data[k]["step"]) > 1]
        for j, k in enumerate(sorted(loops, key=lambda k: float(data[k]["rgb_rmse"]))[:3]):
            row = data[k]
            y = 0.32 - j * 0.079
            text.text(0, y, label(k), fontsize=9.5)
            text.text(0.75, y, f"{float(row['total_s']):.3f}", ha="right", fontsize=9.5)
            text.text(0.99, y, f"{float(row['rgb_rmse']):.5f}", ha="right", fontsize=9.5)
    text.text(
        0,
        0.02,
        f"{n} ADMM settings on the frontier" if n != 1 else "1 ADMM setting on the frontier",
        fontsize=10.5,
        fontweight="bold",
        color=ORANGE,
    )
    list_legend(fig, {typ(k) for k in data})
    save(fig, "frontier.png")


def by_scene(data):
    """Show how the efficient set changes from one scene to another."""
    fig, axes = plt.subplots(2, 5, figsize=(17, 8))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.77, bottom=0.18, wspace=0.33, hspace=0.44)
    header(
        fig,
        "The same budget buys different quality in each scene",
        "CPU seconds on a log scale vs linear RGB RMSE. Each panel has its own axes. Rings identify scene-specific efficient settings.",
    )
    individual = rows("quality")
    front = rows("frontier")
    for p, ax in zip(PARENTS, axes.ravel()):
        points = {r["key"]: r for r in individual if r["parent"] == p and r["reference"] == "mean"}
        efficient = [
            r["key"]
            for r in front
            if r["reference"] == "mean" and r["parent"] == p and r["on_frontier"] == "True"
        ]
        axes_points(ax, points, efficient, True)
        ax.set_title(p, fontsize=10, pad=10)
    list_legend(fig, {typ(k) for k in data})
    save(fig, "by-scene.png")


def align_components(data):
    # Choose actual records at both medians to make stacks add back to total.
    """Recover the component breakdown from the trial representing each median."""
    grouped = defaultdict(lambda: defaultdict(list))
    for x in rows("timings"):
        grouped[x["parent"], x["key"]][x["repeat"]].append(x)
    points = []
    for key in data:
        for p in PARENTS:

            def mid(v):
                """Choose the middle total time with stable ties across repeats."""
                return sorted(
                    v, key=lambda x: (float(x["total_s"]), int(x["repeat"]), int(x["rep"]))
                )[1]

            # Select whole trial records at both median steps. Independent component medians need
            # not add up to the displayed total.
            x = mid([mid(v) for v in grouped[p, key].values()])
            points.append(
                dict(
                    parent=p,
                    key=key,
                    total_s=float(x["total_s"]),
                    render_s=float(x["render_s"]),
                    copy_s=float(x["copy_s"]),
                    stats_s=float(x["stats_s"]),
                    map_w_s=float(x["maps_s"]) + float(x["weight_s"]),
                    setup_s=float(x["setup_s"]),
                    denoiser_s=float(x["denoiser_s"]),
                    solver_s=float(x["solver_sync_s"]),
                )
            )
    fields = [k for k in points[0] if k.endswith("_s")]
    means = []
    for key in data:
        row = dict(
            parent="ALL",
            key=key,
            **{f: np.mean([x[f] for x in points if x["key"] == key]) for f in fields},
        )
        assert abs(row["total_s"] - sum(row[f] for f in fields[1:])) < 1e-9
        assert abs(float(data[key]["total_s"]) - row["total_s"]) < 1e-9
        means.append(row)
    write("component-shares", points + means)
    return means


def cost_plot(data):
    """Plot measured components in order of end-to-end runtime."""
    means = sorted(align_components(data), key=lambda x: x["total_s"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 10), gridspec_kw={"width_ratios": [1.65, 1.0]})
    fig.subplots_adjust(left=0.205, right=0.96, top=0.81, bottom=0.11, wspace=0.11)
    header(
        fig,
        "Where the CPU time goes",
        "One row per setting. Components come from each parent’s actual median-time run, then average across the ten parents.",
    )
    layers = [
        ("render_s", "Render", "#345989"),
        ("copy_s", "Extraction", "#89a8d2"),
        ("stats_s", "Statistics", "#dfaa3c"),
        ("map_w_s", "Map + W", "#bb672e"),
        ("setup_s", "Filter setup", "#9883bd"),
        ("denoiser_s", "Denoiser", "#03837d"),
        ("solver_s", "Updates + sync", "#ee835e"),
    ]
    total = np.asarray([r["total_s"] for r in means])
    y = np.arange(len(means))
    for i, ax in enumerate(axes):
        offset = np.zeros_like(total)
        for k, name, color in layers:
            width = np.asarray([r[k] for r in means])
            if i:
                width = width / total * 100
            ax.barh(y, width, height=0.71, left=offset, color=color, label=name)
            offset += width
        ax.set_title(
            "Share of total" if i else "Seconds from ready scene to output", pad=12, fontsize=12
        )
        ax.set_yticks(y, labels=[] if i else [label(x["key"]) for x in means], fontsize=9)
        ax.set_ylim(len(means) - 0.5, -0.5)
        ax.set_xlim(0, 100 if i else max(total) * 1.04)
        ax.tick_params(axis="both", length=0)
        if i:
            ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=7,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.019),
    )
    save(fig, "components.png")


def effects_plot():
    """Show paired effects by budget using the averaged target."""
    effects = {
        (r["contrast"], r["candidate"], r["metric"]): r
        for r in rows("effects")
        if r["reference"] == "mean" and r["spp"] != "both"
    }
    labels = []
    for contrast, keys, name in (
        (
            "weight",
            [
                "frozen/k2/firefly@8",
                "frozen/k2/firefly@32",
                "frozen/k8/firefly@8",
                "frozen/k8/firefly@32",
                "oidn/k2/firefly@8",
            ],
            "vs scalar",
        ),
        (
            "iteration",
            [
                "frozen/k2/firefly@8",
                "frozen/k2/firefly@32",
                "frozen/k8/firefly@8",
                "frozen/k8/firefly@32",
                "oidn/k2/firefly@8",
            ],
            "vs first",
        ),
        (
            "K8-vs-K2",
            [
                "frozen/k8/scalar@8",
                "frozen/k8/firefly@8",
                "frozen/k8/scalar@32",
                "frozen/k8/firefly@32",
            ],
            "vs K2",
        ),
    ):
        for k in keys:
            labels.append((contrast, k, label(k) + "   " + name))
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5))
    fig.subplots_adjust(left=0.255, right=0.97, top=0.80, bottom=0.12, wspace=0.12)
    header(
        fig,
        "Does the penalty or the extra iteration help?",
        "Percent gain in parent means. Bars show 95% paired bootstrap intervals. Positive favors the named loop. Spp follows the dot.",
    )
    for ax, v, title in zip(
        axes, ("q", "rgb_rmse"), ("Relative RMSE, q", "Absolute linear RGB RMSE")
    ):
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        for i, (name, k, desc) in enumerate(labels):
            r = effects.get((name, k, v))
            if not r:
                ax.text(
                    0.53,
                    i,
                    "Unavailable",
                    transform=ax.get_yaxis_transform(),
                    color=MUTED,
                    va="center",
                )
                continue
            color = {"weight": TEAL, "iteration": ORANGE, "K8-vs-K2": PURPLE}[name]
            x, lo, hi = map(float, [r["gain_pct"], r["gain_lo"], r["gain_hi"]])
            ax.plot([lo, hi], [i, i], lw=2, color=color)
            ax.scatter([x], [i], s=40, c=color, edgecolor="white", lw=0.7, zorder=5)
        for cut in (4.5, 9.5):
            ax.axhline(cut, color=GRID, lw=1)
        ax.set_yticks(
            range(len(labels)), [v[2] for v in labels] if ax is axes[0] else [], fontsize=9.5
        )
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(length=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}%"))
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=12, fontsize=12)
    fig.text(
        0.255,
        0.04,
        "Each first-call comparison uses the actual first output on identical draws. Timing comparisons use separately rendered calls.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "effects.png")


def cross_host(cpu):
    """Compare the two machines using their separate measured summaries."""
    old = get_summary(ORIGINAL)
    overlap = sorted(set(cpu) & set(old))
    write(
        "cross-host",
        [
            dict(
                host=host,
                key=k,
                **{
                    f: x[k][f]
                    for f in (
                        "spp",
                        "total_s",
                        "render_s",
                        "stats_s",
                        "maps_s",
                        "denoiser_s",
                        "q",
                        "rgb_rmse",
                        "dim_rmse",
                        "highlight_rmse",
                    )
                },
            )
            for host, x in (("Ryzen CPU", cpu), ("T4 host", old))
            for k in overlap
        ],
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.748, bottom=0.195, wspace=0.1)
    header(
        fig,
        "CPU and T4 pipelines on the same ten scenes",
        "Both panels show frozen FFDNet K8 loops. RGB-only OIDN was measured only on CPU and OptiX only on T4. Draws and time scales differ.",
    )
    kinds = set()
    for j, (ax, points, title, sub) in enumerate(
        zip(
            axes,
            (cpu, old),
            ("Ryzen 9 6900HS  ·  8 CPU threads", "Tesla T4 + two Xeon vCPUs  ·  original E07"),
            (
                "LLVM rendering, CPU FFDNet and OIDN",
                "CUDA rendering and FFDNet, CPU OIDN, GPU OptiX",
            ),
        )
    ):
        extra = [
            k
            for k in points
            if k.startswith("optix/single" if j else "rgb/single") and k.endswith(("@8", "@32"))
        ]
        pts = {k: points[k] for k in overlap + extra}
        kinds.update(map(typ, pts))
        axes_points(ax, pts)
        ax.text(0, 1.13, title, transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.text(0, 1.06, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    axes[0].set_ylabel("Linear RGB RMSE", labelpad=12)
    list_legend(fig, kinds)
    save(fig, "hardware.png")


def break_plot():
    """Plot equivalent extra samples and identify unstable cost estimates."""
    selected = rows("break-even")
    keys = sorted({x["key"] for x in selected}, key=lambda k: (int(k.split("@")[1]), k))
    cells = {(r["parent"], r["key"]): r for r in selected}
    fig, ax = plt.subplots(figsize=(14, 7.6))
    fig.subplots_adjust(left=0.207, right=0.97, top=0.78, bottom=0.215)
    header(
        fig,
        "How many extra raw samples could the loop time buy?",
        "Loop minus the same denoiser once, divided by the local raw seconds per sample. These estimates do not imply an error match.",
    )
    x = np.full((10, len(keys)), np.nan)
    for i, p in enumerate(PARENTS):
        for j, k in enumerate(keys):
            r = cells[p, k]
            if r.get("estimated_extra_spp"):
                x[i, j] = float(r["estimated_extra_spp"])
    bound = max(1.0, np.nanpercentile(x, 90)) if np.isfinite(x).any() else 1.0
    ax.imshow(x, aspect="auto", cmap="Blues", vmin=0, vmax=bound * 1.25)
    for i, p in enumerate(PARENTS):
        for j, k in enumerate(keys):
            r = cells[p, k]
            v = x[i, j]
            t = f"{v:.1f}" if np.isfinite(v) else "—"
            if r["stable"] != "True":
                t += "*"
            ax.text(
                j,
                i,
                t,
                color="white" if v > bound * 0.7 else INK,
                va="center",
                ha="center",
                fontsize=9.5,
            )
    ax.set_yticks(range(10), PARENTS, fontsize=10)
    ax.set_xticks(
        range(len(keys)),
        [label(k).replace("native scalar", "native").replace(" · ", "\n") for k in keys],
        rotation=40,
        ha="right",
        fontsize=8.8,
    )
    ax.tick_params(length=0)
    fig.text(
        0.055,
        0.035,
        f"Raw intervals are 8–16 and 32–64 spp. Asterisks flag missing or unstable slopes and timing reversals. Color saturates at {bound * 1.25:.0f} extra spp.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "break-even.png")


def make():
    """Assemble the CPU timing figures from the published score and cost tables."""
    data = get_summary()
    efficient = [
        r["key"]
        for r in rows("frontier")
        if r["reference"] == "mean" and r["parent"] == "ALL" and r["on_frontier"] == "True"
    ]
    frontier_plot(data, efficient)
    by_scene(data)
    cost_plot(data)
    effects_plot()
    cross_host(data)
    break_plot()
    files = [
        *OUT.glob("*.png"),
        *[
            OUT / (n + ".csv")
            for n in (
                "component-shares",
                "summary",
                "frontier",
                "effects",
                "break-even",
                "cross-host",
                "timings",
                "quality",
            )
        ],
        ORIGINAL / "summary.csv",
    ]
    write_json(OUT / "figures.json", {p.as_posix(): sha256(p) for p in files})
    print([p.name for p in OUT.glob("*.png")])


if __name__ == "__main__":
    make()
