"""E13 plots and deterministic case panels. Only saved scores select examples."""

import hashlib
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.bright_dark_errors.metrics import crop_box, display_rgb
from admmdenoising.studies.intermediate_training.data import (
    check,
    digest,
    immutable,
    read_json,
    read_rows,
    sha256,
    verify,
)
from admmdenoising.studies.pooled_variance.maps import Maps

from .cpu import reader_for, weight
from .design import DEV, GRID, OLD, OUT, SEEDS, TEST, checked_run, guarded, hashes, verify_files
from .verify import save

INK, GRAY, TEAL, RUST, BLUE = "#172d40", "#53697b", "#027567", "#b4482b", "#385d9c"
COLORS = {"S": BLUE, "F": RUST, "P": TEAL}
NAMES = {"S": "Scalar", "F": "Firefly", "P": "Pooled"}
TITLE = {DEV: "Development   /   10 parents", TEST: "Exploratory reuse   /   20 E10 parents"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
    }
)


def emit(fig, p, caption):
    """Serialize the plot and record its dimensions, digest and caption."""
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=125, facecolor="white", metadata={"Software": "E13"})
    plt.close(fig)
    raw = stream.getvalue()
    h = hashlib.sha256(raw).hexdigest()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pending.png")
        tmp.write_bytes(raw)
        tmp.replace(p)
    verify(p, h)
    with Image.open(p) as im:
        size = list(im.size)
        im.verify()
    return dict(file=p.name, sha256=h, pixels=size, caption=caption)


def curves(folder):
    """Plot development error over the full penalty grid for each solver."""
    rows = {r["arm"]: r for r in read_rows(folder / "grid.csv")}
    winners = read_json(folder / "selection.json")["grids"]["dense"]["full"]["decisions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.35))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.19, top=0.73, wspace=0.22)
    fig.text(0.04, 0.925, "Error across the 13 development centers", fontsize=18, weight="bold")
    fig.text(
        0.04,
        0.857,
        "10 parents    /    60 observations    /    3 paired fits    /    Mean reference    /    Lower is better",
        color=GRAY,
        fontsize=10.5,
    )
    for ax, key, title in zip(
        axes, ("q", "rgb_rmse"), ("Normalized RGB error  q", "Linear RGB RMSE  e"), strict=True
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.grid(axis="y", color="#dce4e8", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.set_xlim(0.011, 0.77)
        ticks = ["0.03125", "0.125", "0.2", "0.3", "0.4", "0.5", "0.6", "0.75"]
        ax.set_xticks(list(map(float, ticks)), ticks, fontsize=8.7)
        ax.set_xlabel("Mean penalty  ρ", fontsize=9, labelpad=7)
        ax.axhline(float(rows["O"][key]), color=GRAY, lw=1.2, ls=(0, (4, 3)))
        for k in "SFP":
            y = [float(rows[k + "@" + r][key]) for r in GRID]
            color = COLORS[k]
            ax.plot(list(map(float, GRID)), y, color=color, lw=1.8)
            for r, val in zip(GRID, y, strict=True):
                ax.plot(
                    float(r),
                    val,
                    "o",
                    ms=6 if r in OLD else 4.5,
                    mec=color,
                    mew=1.6,
                    mfc="white" if r in OLD else color,
                )
    legend = [
        Line2D([0], [0], color=COLORS[k], lw=2, label=NAMES[k] + "   ρ* " + winners[k]["rho"])
        for k in "SFP"
    ]
    legend += [
        Line2D([0], [0], color=GRAY, ls="--", label="One pass"),
        Line2D([0], [0], color=GRAY, ls="", marker="o", mfc="white", label="Original center"),
        Line2D([0], [0], color=GRAY, ls="", marker="o", ms=4, label="Added center"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.006),
    )
    return fig


def primary(r):
    """Select the mean reference, averaged fits and combined sample budgets."""
    return r["reference"] == "mean" and r["training_seed"] == "mean" and r["spp"] == "both"


def paired(folder, split):
    """Show paired estimates alongside the underlying scene differences."""
    index = {r["name"]: r["contrast"] for r in read_rows(folder / "contrast-index.csv")}
    prefix = "dense/folds/" if split == DEV else ""
    names = [prefix + "P(S)-S(S)", prefix + "P(P)-S(S)"]
    labels = ["Matched", "Independently tuned"]
    if split == DEV:
        names.append("original/folds/P(P)-S(S)")
        labels.append("Original grid, independently tuned")
    resolved = {}
    for name, label in zip(names, labels, strict=True):
        resolved.setdefault(index[name], []).append(label)
    items = {k: " + ".join(v) for k, v in resolved.items()}
    rows = {
        (r["contrast"], r["parent"]): r
        for r in read_rows(folder / "by-parent.csv.gz")
        if primary(r) and r["contrast"] in items
    }
    effects = {
        r["contrast"]: r
        for r in read_rows(folder / "effects.csv")
        if primary(r) and r["contrast"] in items
    }
    parents = sorted({p for _, p in rows})
    check(
        len(parents) == (10 if split == DEV else 20) and set(effects) == set(items), "Plot support"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2 + 0.345 * len(parents)))
    fig.subplots_adjust(
        left=0.245,
        right=0.969,
        wspace=0.16,
        top=1 - 1.75 / fig.get_figheight(),
        bottom=0.97 / fig.get_figheight(),
    )
    high = fig.get_figheight()
    title = (
        "Pooled minus scalar on each excluded development parent"
        if split == DEV
        else "Pooled minus scalar on the 20 reused test parents"
    )
    fig.text(0.035, 1 - 0.36 / high, title, weight="bold", fontsize=17)
    fig.text(
        0.035,
        1 - 0.65 / high,
        TITLE[split]
        + "    /    Both sample counts and all three fits    /    Negative differences favor pooled",
        fontsize=10,
        color=GRAY,
    )
    palette = (TEAL, RUST, BLUE)
    offsets = np.linspace(-0.21, 0.21, len(items)) if len(items) > 1 else [0.0]
    marks = ("o", "D", "s")
    legends = [
        Line2D([0], [0], color=palette[i], marker=marks[i], ls="", label=label, ms=6)
        for i, label in enumerate(items.values())
    ]
    fig.legend(
        handles=legends,
        loc="upper left",
        bbox_to_anchor=(0.027, 1 - 0.77 / high),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    for j, (ax, m, title) in enumerate(
        zip(axes, ("q", "e"), ("Δq   /   Normalized error", "Δe   /   RGB RMSE"), strict=True)
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=9)
        ax.set_ylim(len(parents) + 1.1, -0.6)
        ax.set_yticks(
            list(range(len(parents))) + [len(parents) + 0.38],
            parents + ["Mean and 95% interval"] if j == 0 else [""] * (len(parents) + 1),
            fontsize=9.7,
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9.1)
        ax.axvline(0, color="#81909e", lw=1.1, zorder=1)
        ax.grid(axis="x", color="#dce4e8", lw=0.6)
        ax.set_axisbelow(True)
        for i in range(0, len(parents), 2):
            ax.axhspan(i - 0.47, i + 0.47, color="#f1f6f8", zorder=0)
        ax.axhline(len(parents) - 0.35, color="#c3cfd7", lw=1)
        for i, key in enumerate(items):
            vals = [float(rows[key, p][m + "_delta"]) for p in parents]
            center, low, up = [float(effects[key][m + "_delta" + s]) for s in ("", "_lo", "_hi")]
            check(abs(np.mean(vals) - center) < 1e-12, "Plotted mean")
            ax.scatter(
                vals,
                np.arange(len(parents)) + offsets[i],
                color=palette[i],
                marker=marks[i],
                s=30,
                zorder=4,
            )
            y = len(parents) + 0.38 + offsets[i]
            ax.hlines(y, low, up, color=palette[i], lw=2)
            ax.scatter(center, y, color=palette[i], marker=marks[i], s=35, zorder=4)
        ax.margins(x=0.10)
        ax.locator_params(axis="x", nbins=5)
    caption = (
        "Intervals resample parents with the realized fold choices fixed. The fitting sets overlap."
        if split == DEV
        else ("Intervals resample the same 20 E10 parents. These comparisons are exploratory.")
    )
    fig.text(0.035, 0.23 / high, caption, color=GRAY, fontsize=9.5)
    return fig


def choose(rows, a, b):
    """Rank cases using the matched whole-frame scores of the requested settings."""
    cases = sorted({case for case, _, k in rows if k == a})
    ranking = []
    for case in cases:
        by_seed = {s: float(rows[case, s, a]["q"]) - float(rows[case, s, b]["q"]) for s in SEEDS}
        effect = float(np.mean(list(by_seed.values())))
        # Choose the fit nearest the case mean so the displayed crop represents the case's rank
        # without favoring an extreme seed.
        seed = min(SEEDS, key=lambda s: (abs(by_seed[s] - effect), s))
        ranking.append(
            dict(
                case=case,
                training_seed=seed,
                case_delta=effect,
                fit_delta=by_seed[seed],
                candidate=a,
                baseline=b,
            )
        )
    ranking.sort(key=lambda r: (r["case_delta"], r["case"]))
    return [
        dict(role=k, rank=i + 1, **ranking[i])
        for k, i in (
            ("Best", 0),
            ("Lower median", (len(ranking) - 1) // 2),
            ("Worst", len(ranking) - 1),
        )
    ]


def load_image(row):
    """Open the recorded prediction array for one selected row."""
    p = Path(row["prediction"])
    verify(p, row["archive_sha256"])
    with np.load(p, allow_pickle=False) as z:
        x = z[row["array"]]
    check(digest(x) == row["prediction_sha256"], p)
    return x


def crops(reader, split, rows, a, b, title):
    """Display selected methods and references at matching crop coordinates."""
    selected = choose(rows, a, b)
    cases = {e["case"]: e for e in reader.cases}
    fig = plt.figure(figsize=(12.0, 13.1))
    fig.text(0.036, 0.974, title, fontsize=17, weight="bold", va="center")
    fig.text(
        0.036,
        0.950,
        TITLE[split]
        + "   /   Fixed display    /    64 × 64 pixels    /    Negative Δq favors pooled",
        fontsize=10.5,
        color=GRAY,
    )
    cmap, wcmap = matplotlib.colormaps["magma"], matplotlib.colormaps["viridis"]
    scale, ws = Normalize(0, 0.10, clip=True), Normalize(0.1, 1.9, clip=True)

    def panel(x, y, arr, caption):
        """Add one image at the specified location with its caption."""
        ax = fig.add_axes([x, y, 0.131, 0.12])
        ax.imshow(arr, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(caption, fontsize=9.4, pad=3.1, color=GRAY)
        return ax

    for i, r in enumerate(selected):
        case, seed = r["case"], r["training_seed"]
        e = cases[case]
        bundle = reader.load(e)
        raw = bundle["beauty"]
        ref = reader.targets(e)["mean"]
        o, z, w = [load_image(rows[case, seed, k]) for k in ("O", a, b)]
        m = Maps(bundle)
        patterns = []
        for k in (b, a):
            W, info = weight(m, k)
            check(info["w_sha256"] == rows[case, seed, k]["w_sha256"], "Crop W")
            patterns.append(W / float(k[2:]))
        x, y, x0, y0, change = crop_box(w, z, ref)
        r.update(x=x, y=y, x0=x0, y0=y0, squared_luma_error_change=change, box=64)
        cut = np.s_[y0 : y0 + 64, x0 : x0 + 64]
        yt = 0.920 - 0.294 * i
        fig.text(0.036, yt, r["role"] + "   /   " + case, fontsize=11, weight="bold", va="center")
        delta = f"Case Δq {r['case_delta']:+.5f}    /    Fit {seed}  {r['fit_delta']:+.5f}"
        fig.text(0.955, yt, delta, fontsize=9.7, ha="right", va="center", color=INK)
        xs = [0.036 + j * 0.158 for j in range(6)]
        ax = panel(xs[0], yt - 0.145, display_rgb(ref), "Reference location")
        ax.add_patch(
            Rectangle(
                (x0 - 0.5, y0 - 0.5), 64, 64, linewidth=1.4, edgecolor="#ffcf57", facecolor="none"
            )
        )
        titles = ["Raw", "Reference", "One pass", "Scalar  ρ " + b[2:], "Pooled  ρ " + a[2:]]
        for col, (image, cap) in enumerate(zip((raw, ref, o, w, z), titles, strict=True), 1):
            panel(xs[col], yt - 0.145, display_rgb(image[cut]), cap)
        for col, (pattern, k) in enumerate(zip(patterns, ("Scalar", "Pooled"), strict=True)):
            panel(xs[col], yt - 0.282, wcmap(ws(pattern[cut])), k + "  W / ρ")
        for col, (pred, t) in enumerate(
            zip((raw, o, w, z), ("Raw", "One pass", "Scalar", "Pooled"), strict=True), 2
        ):
            err = np.abs((pred[cut].astype(float) - ref[cut]) @ LUMA)
            panel(xs[col], yt - 0.282, cmap(scale(err)), "|Error|   " + t)
    for x, cm, norm, text in (
        (0.037, wcmap, ws, "Relative weight  W / ρ"),
        (0.531, cmap, scale, "Absolute luminance error (capped at 0.10)"),
    ):
        fig.text(x, 0.038, text, fontsize=9, weight="bold")
        bar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cm),
            cax=fig.add_axes([x, 0.026, 0.416, 0.008]),
            orientation="horizontal",
            ticks=np.linspace(norm.vmin, norm.vmax, 5),
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8, pad=2)
    return fig, selected


def draw(split):
    """Render the permitted split's plots and record the selected cases."""
    check(split in (DEV, TEST), split)
    reader = reader_for(split, checked_run())
    folder = OUT / split
    verify_files(read_json(folder / "analysis.json")["files"])
    figs = []
    if split == DEV:
        figs.append(
            emit(
                curves(folder),
                folder / "grid.png",
                "Primary development means at all 13 centers. Each solver selects one global center by q.",
            )
        )
    figs.append(
        emit(
            paired(folder, split),
            folder / "paired.png",
            "Each marker averages both sample counts, three renders and all fits. Intervals condition on the choices.",
        )
    )
    main = {r["name"]: r for r in read_rows(folder / "contrast-index.csv")}
    rows = {
        (r["case"], int(r["training_seed"]), r["arm"]): r
        for r in read_rows(folder / "per-case.csv.gz")
        if r["reference"] == "mean"
    }
    same = main["P(S)-S(S)"]["contrast"] == main["P(P)-S(S)"]["contrast"]
    details = []
    for name, title, label in [
        ("matched", "Matched", "P(S)-S(S)"),
        ("tuned", "Independently tuned", "P(P)-S(S)"),
    ]:
        if name == "tuned" and (split == DEV or same):
            continue
        a, b = main[label]["candidate"], main[label]["baseline"]
        if same and split == TEST:
            title = "Matched and independently tuned"
        fig, selected = crops(reader, split, rows, a, b, title + " pooled and scalar predictions")
        figs.append(
            emit(
                fig,
                folder / ("crops-" + name + ".png"),
                title + " comparison. Best, lower median and worst Δq.",
            )
        )
        details += [dict(contrast=label, also_tuned=same, **r) for r in selected]
    save(folder / "crops.csv", details)
    files = hashes([folder / k["file"] for k in figs] + [folder / "crops.csv"])
    immutable(
        folder / "figures.json",
        dict(source=sha256(Path(__file__)), split=split, figures=figs, files=files),
    )
    print(split, "figures", len(figs), "crops", len(details), flush=True)


if __name__ == "__main__":
    guarded(lambda: draw(sys.argv[1]))
