"""Fixed E12 visual summaries, anchored to raw case scores and saved linear arrays."""

import hashlib
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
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

from .cpu import get_reader
from .design import (
    DEV,
    OUT,
    REPS,
    ROLES,
    SEEDS,
    TEST,
    checked_run,
    gate,
    guarded,
    hashes,
    verify_files,
)
from .stats import label, primary
from .verify import save

NAVY = "#172d40"
GRAY = "#52677a"
TEAL = "#00766c"
RUST = "#b1492b"
PALE = "#f2f6f8"
TITLE = {DEV: "Development  /  10 parents", TEST: "Exploratory test reuse  /  20 parents"}
LABELS = {
    "O": "one pass",
    "S": "scalar",
    "F": "firefly",
    "P": "pooled",
    "shift": "mean shift",
    "shuffle": "mean shuffle",
    "smooth": "mean smooth",
    "flip": "flip",
    "brightness": "brightness",
    "gradient": "gradient",
    "absolute": "absolute residual",
    "variance": "local variance",
    "R": "relative residual",
    "flat": "flat",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
    }
)


def name(k):
    """Expand internal penalty identifiers into readable plot labels."""
    if k in LABELS:
        return LABELS[k]
    if k.startswith("rank-"):
        return "ranked " + LABELS[k[5:]]
    parts = k.split("-")
    return f"shift ({parts[1]}, {parts[2]})" if k.startswith("shift") else " ".join(parts)


def emit(fig, p):
    """Save the rendered figure and return its pixel dimensions and digest."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125, facecolor="white", metadata={"Software": "E12"})
    plt.close(fig)
    raw = buf.getvalue()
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
    return dict(file=p.name, sha256=h, pixels=size)


def forest(split, section, rows):
    # The paired intervals are computed on parents with the fit set held fixed.
    """Plot paired effects with uncertainty and retain the coordinates behind each row."""
    groups = []
    for r in rows:
        group = r["conditioning"].capitalize() + " conditioning"
        if not groups or groups[-1][0] != group:
            groups.append((group, []))
        groups[-1][1].append(r)
    lines = []
    for title, values in groups:
        lines.extend([title, *values])
    n = len(lines)
    height = 2.2 + 0.316 * n
    fig = plt.figure(figsize=(12.35, height))
    ax = fig.add_axes([0.36, 1.02 / height, 0.39, (height - 2.0) / height])
    fig.text(0.035, 1 - 0.34 / height, section, weight="bold", fontsize=16, va="center")
    fig.text(
        0.035,
        1 - 0.65 / height,
        TITLE[split] + "   •   K8, ρ = 0.5   •   Mean-reference q, paired by scene",
        fontsize=10.5,
        color=GRAY,
        va="center",
    )
    fig.text(
        0.773,
        1 - 0.65 / height,
        "Gain (%)   [95% interval]",
        weight="bold",
        fontsize=9.5,
        va="center",
    )
    fig.text(0.967, 1 - 0.65 / height, "Wins", weight="bold", fontsize=9.5, ha="right", va="center")
    ax.set_ylim(n - 0.5, -0.5)
    low = min(0, min(float(r["q_gain_lo"]) for r in rows))
    high = max(0, max(float(r["q_gain_hi"]) for r in rows))
    margin = max((high - low) * 0.07, 0.1)
    ax.set_xlim(low - margin, high + margin)
    ax.axvline(0, color="#678091", linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e8ed", linewidth=0.65)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelsize=9, pad=6)
    ax.spines[:].set_visible(False)
    tr = ax.get_yaxis_transform()
    points = []
    for i, r in enumerate(lines):
        if isinstance(r, str):
            ax.add_patch(
                Rectangle(
                    (-0.85, i - 0.44),
                    2.42,
                    0.88,
                    transform=tr,
                    facecolor=PALE,
                    zorder=2,
                    clip_on=False,
                    edgecolor="none",
                )
            )
            ax.text(-0.83, i, r, transform=tr, va="center", weight="bold", color=TEAL)
            continue
        a, b = r["candidate"], r["baseline"]
        value, lo, hi = [float(r["q_gain" + k]) for k in ("", "_lo", "_hi")]
        c = TEAL if value >= 0 else RUST
        ax.plot([lo, hi], [i, i], color=c, linewidth=1.7, solid_capstyle="round")
        ax.scatter(value, i, s=35, color=c, edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(
            -0.83,
            i,
            name(a).capitalize() + " vs " + name(b),
            transform=tr,
            va="center",
            fontsize=9.8,
        )
        ax.text(
            1.059,
            i,
            f"{value:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
            transform=tr,
            va="center",
            fontsize=9.5,
        )
        ax.text(
            1.56,
            i,
            r["q_wins"] + "/" + r["parents"],
            transform=tr,
            va="center",
            ha="right",
            fontsize=9.5,
        )
        points.append(
            {k: r[k] for k in ("contrast", "q_gain", "q_gain_lo", "q_gain_hi", "q_wins", "parents")}
        )
    fig.text(
        0.555,
        0.42 / height,
        "q gain (%)   •   Positive favors the first method",
        ha="center",
        weight="bold",
    )
    fig.text(
        0.035,
        0.15 / height,
        "Intervals use 10,000 paired parent draws. Wins require Δq < −0.0000001. Same fitted models throughout.",
        fontsize=9,
        color=GRAY,
    )
    return fig, points


def choose(rows, g, a, b):
    """Lower median of seed means, nearest fit, then nearest individual baseline."""
    names = REPS.get(b, [b])
    cases = sorted({case for case, _, c, k in rows if c == g and k == a})
    ranking = []
    for case in cases:
        by_seed = {}
        for seed in SEEDS:
            ca = float(rows[case, seed, g, a]["q"])
            controls = [float(rows[case, seed, g, k]["q"]) for k in names]
            by_seed[seed] = ca - np.mean(controls)
        # First find a representative training fit, then the closest actual control within that
        # fit. Averages of shifted maps do not correspond to a single saved image.
        effect = float(np.mean(list(by_seed.values())))
        seed = min(SEEDS, key=lambda s: (abs(by_seed[s] - effect), s))
        actual = [
            float(rows[case, seed, g, a]["q"]) - float(rows[case, seed, g, k]["q"]) for k in names
        ]
        idx = min(range(len(names)), key=lambda i: (abs(actual[i] - by_seed[seed]), i))
        ranking.append(
            dict(
                contrast=label(g, a, b),
                case=case,
                training_seed=seed,
                case_delta=effect,
                fit_delta=float(by_seed[seed]),
                shown_delta=actual[idx],
                conditioning=g,
                candidate=a,
                baseline=b,
                realization=names[idx],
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


def load_image(row, map_only=False):
    """Load the registered linear image or its corresponding penalty map."""
    p = Path(row["maps" if map_only else "prediction"])
    verify(p, row["archive_sha256"])
    with np.load(p, allow_pickle=False) as z:
        x = z[row["array"]]
    check(digest(x) == row["w_sha256" if map_only else "prediction_sha256"], p)
    return x


def crops(split, reader, rows, maps, g, a, b):
    """Show matched predictions, penalty fields and target details for selected cases."""
    selected = choose(rows, g, a, b)
    cases = {e["case"]: e for e in reader.cases}
    fig = plt.figure(figsize=(12.0, 13.1))
    title = (
        "Pooled vs " + ("mean translation" if split == DEV else "diagonal translation")
        if g == "spatial"
        else "Flat sample weights vs relative residual"
    )
    fig.text(0.036, 0.974, title, fontsize=18, weight="bold", va="center")
    fig.text(
        0.036,
        0.950,
        TITLE[split]
        + "   •   "
        + g.capitalize()
        + " conditioning   •   64 × 64 pixels   •   Negative Δq favors "
        + name(a),
        fontsize=10.5,
        color=GRAY,
    )
    cmap = matplotlib.colormaps["magma"]
    wcmap = matplotlib.colormaps["viridis"]
    scale = Normalize(0, 0.10, clip=True)
    ws = Normalize(0.05, 0.95, clip=True)

    def panel(x, y, arr, caption):
        """Position one image and caption at the shared panel scale."""
        ax = fig.add_axes([x, y, 0.131, 0.12])
        ax.imshow(arr, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(caption, fontsize=9.4, pad=3.1, color=GRAY)
        return ax

    for i, r in enumerate(selected):
        case, seed, real = r["case"], r["training_seed"], r["realization"]
        e = cases[case]
        raw = reader.load(e)["beauty"]
        ref = reader.targets(e)["mean"]
        o, z, w = [load_image(rows[case, seed, g, k]) for k in ("O", a, real)]
        wa, wb = [load_image(maps[case, seed, g, k], True) for k in (a, real)]
        x, y, x0, y0, change = crop_box(w, z, ref)
        r.update(x=x, y=y, x0=x0, y0=y0, squared_luma_error_change=change, box=64)
        cut = np.s_[y0 : y0 + 64, x0 : x0 + 64]
        yt = 0.920 - 0.294 * i
        fig.text(0.036, yt, r["role"] + "   /   " + case, fontsize=11, weight="bold", va="center")
        delta = f"Case Δq {r['case_delta']:+.5f}    •    Fit {seed}  {r['fit_delta']:+.5f}"
        if b == "shift":
            delta += f"    •    Shown  {r['shown_delta']:+.5f}"
        fig.text(0.955, yt, delta, fontsize=9.7, ha="right", va="center", color=NAVY)
        xs = [0.036 + j * 0.158 for j in range(6)]
        ax = panel(xs[0], yt - 0.145, display_rgb(ref), "Reference location")
        ax.add_patch(
            Rectangle(
                (x0 - 0.5, y0 - 0.5), 64, 64, linewidth=1.4, edgecolor="#ffcf57", facecolor="none"
            )
        )
        titles = ["Raw", "Reference", "One pass", name(a).capitalize(), name(real).capitalize()]
        for col, (image, cap) in enumerate(zip((raw, ref, o, z, w), titles, strict=True), 1):
            panel(xs[col], yt - 0.145, display_rgb(image[cut]), cap)
        for col, (weight, k) in enumerate(((wa, a), (wb, real))):
            panel(xs[col], yt - 0.282, wcmap(ws(weight[cut])), "W · " + name(k))
        for col, (pred, t) in enumerate(
            zip((raw, o, z, w), ("Raw", "One pass", titles[3], titles[4]), strict=True), 2
        ):
            err = np.abs((pred[cut].astype(float) - ref[cut]) @ LUMA)
            panel(xs[col], yt - 0.282, cmap(scale(err)), "|Error| · " + t)
    for x, cm, norm, text in (
        (0.037, wcmap, ws, "Weight W"),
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


def draw(split, reader):
    """Render split-specific comparisons with a reproducible example index."""
    folder = OUT / split
    verify_files(read_json(folder / "coverage.json")["files"])
    verify_files(read_json(folder / "analysis.json")["files"])
    effects = [
        r for r in read_rows(folder / "effects.csv") if primary(r) and r["reference"] == "mean"
    ]
    groups = defaultdict(list)
    for row in effects:
        if split == TEST:
            key = ("transfer-effects", "Six fixed comparisons on the exposed scenes")
        elif row["kind"] == "placement":
            key = ("placement-effects", "Where the pooled weights are placed")
        elif row["baseline"].startswith("rank-"):
            key = ("rank-effects", "Pooled weights vs other rankings with the same histogram")
        elif row["conditioning"] == "uniform":
            key = ("uniform-effects", "Native maps with uniform conditioning")
        else:
            key = ("spatial-effects", "Native maps with sample-informed conditioning")
        groups[key].append(row)
    manifest, points, choices = [], [], []
    for (name_, title), subset in groups.items():
        fig, plotted = forest(split, title, subset)
        p = folder / (name_ + ".png")
        manifest.append(dict(title=title, **emit(fig, p)))
        points.extend(dict(file=p.name, **x) for x in plotted)

    def index(name):
        """Look up mean-reference rows for the chosen measurement table."""
        return {
            (r["case"], int(r["training_seed"]), r["conditioning"], r["arm"]): r
            for r in read_rows(folder / name)
            if r.get("reference", "mean") == "mean"
        }

    rows = index("per-case.csv.gz")
    maps = index("maps.csv.gz")
    for g, a, b in [
        ("spatial", "P", "shift" if split == DEV else "shift-64-64"),
        ("uniform", "flat", "R"),
    ]:
        fig, selected = crops(split, reader, rows, maps, g, a, b)
        p = folder / (g + "-crops.png")
        manifest.append(dict(title=label(g, a, b), **emit(fig, p)))
        choices.extend(dict(file=p.name, **x) for x in selected)
    save(folder / "crop-selection.csv", choices)
    save(folder / "plot-data.csv", points)
    immutable(
        folder / "figures.json",
        dict(
            split=split,
            source=sha256(Path(__file__)),
            figures=manifest,
            files=hashes(
                [folder / "crop-selection.csv", folder / "plot-data.csv"]
                + [folder / r["file"] for r in manifest]
            ),
        ),
    )
    print(split, len(manifest), "figures", len(choices), "crop selections", flush=True)


def main():
    """Select the authorized reader and regenerate figures for one split."""
    (split,) = sys.argv[1:]
    check(split in ROLES, split)
    run = checked_run()
    if split == TEST:
        gate()
    draw(split, get_reader(split, run))


if __name__ == "__main__":
    guarded(main)
