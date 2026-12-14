"""Render the six paper figures from archived observations and model outputs."""

from hashlib import sha256
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from admmdenoising.core.weights import LUMA, penalty_map, sample_scores

ROOT = Path(__file__).resolve().parents[1] / "evidence"
INK, SLATE, TEAL, RUST, LINE = "#142e43", "#455c70", "#006d6a", "#ae430e", "#d1dce2"
mpl.rcParams.update(
    {
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": LINE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "mathtext.fontset": "dejavusans",
    }
)


def data(pattern):
    """Read the unique results file matching a study and table name."""
    (path,) = list((ROOT / "report" / "followups").glob(pattern))
    return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def folder(e):
    """Resolve the test prediction directory for one experiment."""
    (path,) = list((ASSETS / "artifacts" / "training" / "followups" / e).glob("*/test-v2"))
    return path


def load_case(case, assets=None):
    """Load noisy observations and average the two independent references in linear RGB."""
    scene, capture = case.split("/")
    loc = (assets or ASSETS) / "data/renders/v2/test-v2" / scene
    with np.load(loc / ("input-" + capture + ".npz")) as file:
        b = dict(file)
    from .inputs import target

    return b, target(loc)


def core(case):
    """Return raw, single-pass, scalar and dominance predictions for a paired frame."""
    with np.load(folder("E10") / "core" / case / "linear.npz") as z:
        return [
            z[k].astype(float)
            for k in [
                "none-snone-raw-k0",
                "frozen-s10-single-k1",
                "frozen-s10-scalar-r0.75-a0-k8",
                "frozen-s10-firefly-r0.75-a0.9-k8",
            ]
        ]


def display(a):
    """Apply Reinhard compression followed by the sRGB display transfer."""
    x = np.maximum(a.astype(float), 0.0)
    v = x / (1 + x)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def canvas(w, h):
    """Create a figure with dimensions in typographic points."""
    return plt.figure(figsize=(w / 72, h / 72))


def label(fig, x, y, s, size=8, c=INK, ha="left", weight="normal"):
    """Place text relative to the upper left corner in points."""
    w, h = fig.get_size_inches() * 72
    fig.text(x / w, 1 - y / h, s, ha=ha, va="center", fontsize=size, color=c, weight=weight)


def panel(fig, x, y, size, a, box=None, **kw):
    """Draw one square image and optionally mark the selected 64-pixel crop."""
    w, h = fig.get_size_inches() * 72
    ax = fig.add_axes([x / w, 1 - (y + size) / h, size / w, size / h])
    ax.set_axis_off()
    artist = ax.imshow(a, interpolation="nearest", **kw)
    if box:
        for width, color in [(1.8, "#132b36"), (0.95, "#fff07a")]:
            ax.add_patch(
                Rectangle((box[0] - 0.5, box[1] - 0.5), 64, 64, fill=False, ec=color, lw=width)
            )
    return artist


def save(fig, name):
    """Write a PDF without a variable creation timestamp."""
    fig.savefig(F / (name + ".pdf"), dpi=450, metadata={"CreationDate": None})
    plt.close(fig)


def hero():
    """Compare crops from the largest scene improvement and regression."""
    crops = data("E10/*/test-v2/crops.csv")
    sel = crops.query("contrast=='primary' & frame=='Full reference'")
    fig = canvas(504, 208)
    for i, txt in enumerate(
        [
            "Full scene",
            "Noisy crop",
            "One call",
            "Scalar (8)",
            "Dominance (8)",
            "OptiX (1)",
            "Reference",
        ]
    ):
        label(fig, 34.5 + i * 72.5, 5.8, txt, 7.95, TEAL if i == 4 else INK, "center", "bold")
    for j, row in enumerate(sel.itertuples()):
        b, t = load_case(row.case)
        y, o, s, f = core(row.case)
        assert np.array_equal(y, b["beauty"])
        with np.load(folder("E10") / "optix" / row.case / "linear.npz") as z:
            opt = z["optix-snone-single-cguides-k1"]
        top = 13 + 99 * j
        box = row.left, row.top
        # Reuse the same reference coordinates for all methods in this row.
        area = np.s_[row.top : row.top + 64, row.left : row.left + 64]
        panel(fig, 0, top, 69, display(t), box)
        label(fig, 34.5, top + 75.3, "Crop RMSE", 7.9, INK, "center", "bold")
        for i, x in enumerate([y, o, s, f, opt, t], 1):
            panel(fig, i * 72.5, top, 69, display(x[area]))
            err = np.sqrt(np.mean(np.square(x[area].astype(float) - t[area])))
            value = f"{err:.5f}" if i < 6 else "Target"
            label(fig, 34.5 + i * 72.5, top + 75.3, value, 8, TEAL if i == 4 else SLATE, "center")
        full_delta = np.sqrt(np.mean((f - t) ** 2)) - np.sqrt(np.mean((s - t) ** 2))
        assert full_delta * row.parent_delta > 0
        title = [
            "A    Outdoor plaza    /    8 samples per pixel",
            "B    Thin fan    /    32 samples per pixel",
        ][j]
        label(fig, 0, top + 87.75, title, 8.15, INK, weight="bold")
        v = row.parent_delta
        word = "lower" if v < 0 else "higher"
        label(
            fig,
            504,
            top + 87.75,
            f"Scene mean   {abs(v):.4f} {word} normalized error with dominance",
            8.0,
            TEAL if v < 0 else RUST,
            "right",
        )
    save(fig, "figure_01_test_crops")


def samples():
    """Compare equal means with different brightest-sample shares."""
    d = data("E04/*/sample-contributions.csv")
    fig = canvas(242, 100)
    for j, title in enumerate(["One large contribution", "Equal contributions"]):
        ax = fig.add_axes([0.105 + 0.485 * j, 0.23, 0.388, 0.60])
        a = d.iloc[j][[f"sample_{i}" for i in range(8)]].values.astype(float)
        ax.set_ylim(0, 5)
        ax.set_xlim(0.45, 8.55)
        ax.set_xticks(range(1, 9))
        ax.set_yticks([0, 2, 4])
        ax.tick_params(pad=2)
        if j == 0:
            ax.set_ylabel("Luminance")
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y", lw=0.45, c=LINE)
        ax.set_axisbelow(True)
        ax.axhline(0.6, ls="--", c=SLATE, lw=0.7, zorder=1)
        ax.bar(
            np.arange(1, 9), a, color=[RUST] + [TEAL] * 7 if j == 0 else TEAL, width=0.75, zorder=2
        )
        ax.set_title(title, fontsize=7.55, pad=5, color=INK, weight="bold")
        ax.set_xlabel("Sample number", labelpad=1)
        ax.text(
            1.92 if not j else 4.5,
            4.28,
            "4.52" if not j else "8 × 0.60",
            fontsize=8.1,
            va="center",
            ha="left" if not j else "center",
            color=RUST if not j else TEAL,
            weight="bold",
        )
        if not j:
            ax.text(5.2, 1.31, "7 × 0.04", ha="center", color=TEAL, fontsize=7.8)
    save(fig, "figure_02_sample_dominance")


def scenes():
    """Order paired scene differences by the dominance versus scalar contrast."""
    d = data("E10/*/test-v2/parent.csv.gz")
    tab = d.query("reference=='mean' & spp=='both' & training_seed=='all'").pivot(
        index="parent", columns="group", values="q"
    )
    f = tab["matched/frozen/k8/firefly"]
    diff = (f - tab["matched/frozen/k8/scalar"]).sort_values()
    direct = (f - tab["frozen/single"]).loc[diff.index]
    names = {"antiquecamera": "Camera", "sheenchair": "Chair"}
    captions = [
        names.get(s.split("-", 1)[1], s.split("-", 1)[1].replace("-", " ").capitalize())
        for s in diff.index
    ]
    fig = canvas(242, 219)
    for i, (a, title, c) in enumerate([(diff, "vs. scalar", TEAL), (direct, "vs. one call", RUST)]):
        ax = fig.add_axes([0.236 + 0.396 * i, 0.14, 0.359, 0.775])
        k = np.arange(20)
        assert a.min() > -0.132 and a.max() < 0.077
        ax.set(ylim=(19.5, -0.5), xlim=(-0.14, 0.085), yticks=k, xticks=[-0.10, 0, 0.05])
        ax.set_xticklabels(["−.10", "0", "+.05"])
        ax.set_yticklabels(captions if i == 0 else [""] * 20, fontsize=7.15)
        for r in range(0, 20, 2):
            ax.axhspan(r - 0.5, r + 0.5, fc="#f0f4f6", ec="none")
        ax.axvline(0, c=SLATE, lw=0.65)
        ax.hlines(k, 0, a, lw=1.5, color=c)
        ax.scatter(a, k, c=c, marker="o" if not i else "s", s=10, zorder=4, lw=0)
        ax.set_title(title, weight="bold", color=c, fontsize=8.6, pad=5)
        ax.tick_params(axis="y", pad=3.5)
    label(fig, 121, 214, "Dominance minus comparison method  (Δq)", 8.2, INK, "center")
    save(fig, "figure_03_scene_differences")


def sweep():
    """Plot the two development errors against the mean penalty."""
    d = data("E13/*/dev-v2/grid.csv")
    d = d.query("reference=='mean' & spp=='both' & training_seed=='mean' & arm!='O'")
    fig = canvas(504, 132)
    opts = [
        ("S", "Scalar", SLATE, "o", "-"),
        ("F", "Dominance", RUST, "^", "--"),
        ("P", "Pooled", TEAL, "s", "-"),
    ]
    for n, (metric, title) in enumerate(
        [("q", "Normalized error q"), ("rgb_rmse", "Linear RGB error e  (× 1,000)")]
    ):
        ax = fig.add_axes([0.072 + 0.5 * n, 0.217, 0.407, 0.55])
        ax.set_title(title, pad=4, fontsize=8.55, weight="bold", color=INK)
        ax.grid(axis="y", lw=0.55, c=LINE)
        ax.set_axisbelow(True)
        best = 0.35 if n == 0 else 0.45
        ax.axvline(best, c="#8195a1", lw=0.75, ls=":")
        for k, name, c, marker, style in opts:
            t = d[d.arm.str.startswith(k + "@")].sort_values("rho")
            assert len(t) == 13 and t.loc[t[metric].idxmin(), "rho"] == best
            ax.plot(
                t.rho,
                t[metric] * (1000 if n else 1),
                label=name,
                color=c,
                marker=marker,
                lw=1.15,
                markersize=3.3,
                markeredgewidth=0.36,
                markeredgecolor="white",
                ls=style,
            )
        ax.text(
            best + 0.012,
            0.917,
            f"Minimum at {best:.2f}",
            transform=ax.get_xaxis_transform(),
            fontsize=7.55,
            color=SLATE,
            bbox={"fc": "white", "ec": "none", "pad": 0.5},
        )
        ax.set_xlim(0.01, 0.77)
        ax.set_xticks(
            [0.03125, 0.125, 0.25, 0.35, 0.45, 0.6, 0.75],
            [".03125", ".125", ".25", ".35", ".45", ".60", ".75"],
        )
        ax.set_xlabel("Mean penalty ρ", labelpad=2.2)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        borderaxespad=0,
        fontsize=8.5,
    )
    save(fig, "figure_05_penalty_tuning")


def placement():
    """Compare aligned and shifted penalties at three preselected ranks."""
    crop = data("E12/*/test-v2/crop-selection.csv")
    cases = crop.query("contrast=='spatial/P/shift-64-64'")
    ledger = data("E12/*/test-v2/maps.csv.gz")
    fig = canvas(504, 199)
    start, step, size = 69.0, 54.55, 51.7
    for i, txt in enumerate(
        [
            "Full scene",
            "Aligned W",
            "Shifted W",
            "Aligned",
            "Shifted",
            "Reference",
            "Aligned err.",
            "Shifted err.",
        ]
    ):
        label(fig, start + size / 2 + i * step, 5.8, txt, 7.35, INK, "center", "bold")
    for j, row in enumerate(cases.itertuples()):
        b, t = load_case(row.case)
        a = sample_scores(b["samples"], b["normal"], b["depth"], b["albedo"], 0.01)
        w = penalty_map(a["pooled-relative"], 0.5, 0.9)
        # A circular shift moves the high penalties away from their original pixels while
        # preserving every weight, including those that cross an edge.
        moved = np.roll(w, (64, 64), axis=(0, 1))
        assert np.array_equal(np.sort(w.ravel()), np.sort(moved.ravel()))
        hashes = set(ledger[ledger.case == row.case].w_sha256)
        assert sha256(moved.tobytes()).hexdigest() in hashes
        with np.load(folder("E11") / row.case / "linear.npz") as z:
            aligned = z[f"{row.training_seed}-P"].astype(float)
        with np.load(folder("E12") / "C" / row.case / "linear.npz") as z:
            shifted = z[f"{row.training_seed}_spatial_shift-64-64"].astype(float)
        rms = lambda x: np.sqrt(np.mean((x - t) ** 2))
        assert abs((rms(aligned) - rms(shifted)) / rms(b["beauty"]) - row.fit_delta) < 1e-9
        top = 12 + 54.7 * j
        box = row.x0, row.y0
        area = np.s_[row.y0 : row.y0 + 64, row.x0 : row.x0 + 64]
        panel(fig, start, top, size, display(t), box)
        panel(fig, start + 5 * step, top, size, display(t[area]))
        for i, x in enumerate([w, moved], 1):
            wm = panel(
                fig, start + i * step, top, size, x[area], cmap="viridis", vmin=0.05, vmax=0.95
            )
        for i, x in enumerate([aligned, shifted], 3):
            panel(fig, start + i * step, top, size, display(x[area]))
            err = np.abs((x[area] - t[area]) @ LUMA)
            em = panel(fig, start + (i + 3) * step, top, size, err, cmap="magma", vmin=0, vmax=0.05)
        name = ["A  Hall of steps", "B  Fresco", "C  Goblets"][j]
        label(fig, 0, top + 6, name, 7.5, weight="bold")
        label(fig, 0, top + 19, f"Rank {row.rank} / 120", 7.8, SLATE)
        label(fig, 0, top + 31, f"Seed {int(row.training_seed)}", 7.8, SLATE)
        label(
            fig,
            0,
            top + 44,
            f"Δq  {row.fit_delta:+.4f}".replace("-", "−"),
            8.1,
            TEAL if row.fit_delta < 0 else RUST,
            weight="bold",
        )
    label(fig, 0, 184, "Penalty W", 8, weight="bold")
    label(fig, 254, 184, "Absolute luminance error", 8, weight="bold")
    for x, length, b, ticks, labs in [
        (57, 156, wm, [0.05, 0.5, 0.95], ["0.05", "0.50", "0.95"]),
        (384, 108, em, [0, 0.025, 0.05], ["0", "0.025", "≥0.05"]),
    ]:
        ax = fig.add_axes([x / 504, 12 / 199, length / 504, 5 / 199])
        cb = fig.colorbar(b, cax=ax, orientation="horizontal", ticks=ticks)
        cb.set_ticklabels(labs)
        cb.ax.tick_params(pad=1, labelsize=7)
        cb.outline.set_visible(False)
    save(fig, "figure_04_spatial_placement")


def failures():
    """Reconstruct bright and dark error masks for the smoke crop."""
    cases = data("E14/*/crops.csv")
    row = cases.query("parent=='media-smoke' & spp==8 & window=='increase'").iloc[0]
    _, t = load_case(row.case)
    y, o, s, f = core(row.case)
    region = np.s_[row.y : row.y + 64, row.x : row.x + 64]
    tau = np.maximum(0.02, 0.5 * (t @ LUMA))
    fig = canvas(242, 135)
    palette = ListedColormap(["#22649a", "#eff2f5", "#be461a"])
    masks = []
    for j, (sname, x) in enumerate(
        [("Noisy", y), ("One call", o), ("Scalar", s), ("Dominance", f), ("Reference", t)]
    ):
        left = 48.8 * j
        label(fig, left + 23, 4.3, sname, 7.15, ha="center", weight="bold")
        panel(fig, left, 10, 46, display(x[region]))
        if j < 4:
            err = (x - t) @ LUMA
            flags = np.where(err > tau, 1, np.where(err < -tau, -1, 0))[region]
            masks.append(flags)
            label(fig, left + 23, 62, "Errors", 7.2, SLATE, "center")
        else:
            raw, once, _, dom = masks
            entered = (once == 0) & (dom != 0)
            assert entered.sum() == 29 and np.all(raw[entered] == dom[entered])
            assert np.all(once[~entered] == dom[~entered])
            flags = np.where(entered, dom, 0)
            label(fig, left + 23, 62, "Added", 7.2, INK, "center", "bold")
        art = panel(fig, left, 68, 46, flags, cmap=palette, vmin=-1, vmax=1)
        p = int((flags > 0).sum())
        m = int((flags < 0).sum())
        if j < 4:
            assert (
                p == row[["raw", "O", "S", "F"][j] + "_bright"]
                and m == row[["raw", "O", "S", "F"][j] + "_dark"]
            )
        else:
            assert (p, m) == (15, 14)
            # Markers are centered on the exact pixel coordinates of the restored errors.
            for k, color in [(-1, "#22649a"), (1, "#be461a")]:
                py, px = np.where(flags == k)
                art.axes.scatter(px, py, s=2.9, marker="o", c=color, lw=0)
        label(fig, left + 20.5, 120, str(p), 7.6, RUST, "right", "bold")
        label(fig, left + 23, 120, "/", 7, SLATE, "center")
        label(fig, left + 25.5, 120, str(m), 7.6, "#22649a", "left", "bold")
    label(fig, 112, 130, "Too bright", 7.35, RUST, "right", "bold")
    label(fig, 121, 130, "/", 7, SLATE, "center")
    label(fig, 130, 130, "Too dark", 7.35, "#22649a", "left", "bold")
    save(fig, "figure_06_bright_dark_errors")


def render(assets, output):
    """Build vector plots and comparison sheets in the requested output directory."""
    global ASSETS, F
    ASSETS = assets
    F = output
    F.mkdir(exist_ok=True, parents=True)
    for draw in (hero, samples, scenes, sweep, placement, failures):
        draw()
        print(draw.__name__)
