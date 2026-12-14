"""Fixed audit/test figure selection. No adjustment of displayed exposure by method or scene."""

import sys
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.bright_dark_errors.metrics import crop_box, display_rgb

from .data import REP, TEST, P, Reader, check, digest, hashes, read, rows, table, write
from .stats import ENDPOINTS, FD, OD, RU, SD, SEEDS, F, O, R, S, contrasts

INK = "#193144"
MUTED = "#526878"
TEAL = "#00796e"
BRICK = "#b84526"
BLUE = "#3165a2"
LINE = "#dce5e9"
LABELS = {
    "primary": "Frozen FFDNet    Firefly vs scalar",
    "a": "a   Guided OIDN    Firefly vs scalar",
    "b": "b   Mixed    Spatial vs uniform in loop",
    "c": "c   Mixed spatial    Loop vs once",
    "d": "d   Selected loop vs guided OIDN once",
    "f": "f    Raw-only    Spatial vs uniform once",
    "frozen-weighted-direct": "Frozen FFDNet    Firefly vs once",
    "frozen-scalar-direct": "Frozen FFDNet    Scalar vs once",
    "spatial-weighted-scalar": "Spatial 1k    Pooled vs scalar",
    "optix-oidn": "Guided OptiX vs guided OIDN once",
}
CROPS = {
    "primary": ("Frozen FFDNet", FD, F + "scalar", F + "firefly"),
    "a": ("Guided OIDN", OD, O + "scalar", O + "firefly"),
    "spatial-weighted-scalar": ("Spatial 1k", SD, S + "scalar", S + "pooled"),
}


def savefig(fig, path):
    """Save a plot at the common resolution on a white background."""
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def forest(out):
    """Plot the paired effect intervals alongside scene-level variation."""
    values = [
        v
        for v in rows(out / "effects.csv")
        if v["training_seed"] == "all" and v["reference"] == "mean"
    ]
    ix = {(v["contrast"], v["metric"], v["spp"]): v for v in values}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.4))
    fig.subplots_adjust(left=0.278, right=0.97, bottom=0.155, top=0.79, wspace=0.18)
    y = [10.7, 9.1, 8.1, 7.1, 6.1, 5.1, 3.5, 2.5, 1.5, 0.5]
    for i, (ax, metric, title) in enumerate(
        zip(axes, ("q", "rgb_rmse"), ("Relative error  ·  Δq", "Linear RGB  ·  ΔRMSE × 1,000"))
    ):
        scale = 1000 if i else 1
        ax.set_ylim(-0.15, 11.4)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=12)
        ax.axvline(0, color=INK, lw=1)
        ax.grid(axis="x", color=LINE, lw=0.7)
        ax.set_axisbelow(True)
        for line in (4.3, 9.9):
            ax.axhline(line, color=LINE, lw=0.9)
        ax.set_yticks(y, list(LABELS.values()) if not i else [""] * len(y))
        ax.tick_params(length=0, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for j, k in enumerate(LABELS):
            row = ix[k, metric, "both"]
            d, l, h = [scale * float(row[n]) for n in ("delta", "lower", "upper")]
            color = TEAL if h < 0 else (BRICK if l > 0 else MUTED)
            ax.plot([l, h], [y[j]] * 2, color=color, lw=2.2, solid_capstyle="round")
            ax.plot(
                d,
                y[j],
                "D" if not j else "o",
                ms=7 if not j else 6,
                mfc=color,
                mec="white",
                mew=0.9,
            )
        if not i:
            ax.get_yticklabels()[0].set_weight("bold")
    label = "Locked test" if out.name == TEST else "Audit dry run"
    fig.text(
        0.025, 0.929, label + "   /   Paired reconstruction errors", fontsize=20, fontweight="bold"
    )
    fig.text(
        0.025,
        0.877,
        "Negative differences favor the first method. Lines show 95% paired parent bootstrap intervals.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.025,
        0.072,
        "Diamond   Primary     •     Lettered rows   Secondary     •     Bottom four rows   Descriptive",
        fontsize=10,
        color=INK,
    )
    fig.text(
        0.025,
        0.037,
        "20 parents, both sample counts. Seed scores averaged within observation. Intervals are unadjusted. Slot e is deferred.",
        fontsize=9,
        color=MUTED,
    )
    savefig(fig, out / "forest.png")

    scene = {
        (v["group"], v["parent"], v["spp"]): float(v["q"])
        for v in rows(out / "parent.csv.gz")
        if v["training_seed"] == "all"
        and v["reference"] == "mean"
        and v["group"] in (F + "firefly", F + "scalar")
    }
    ids = sorted({k[1] for k in scene})
    fig, ax = plt.subplots(figsize=(10, 9.7))
    fig.subplots_adjust(left=0.265, right=0.955, bottom=0.11, top=0.86)
    fig.text(
        0.035,
        0.945,
        label + "   /   Where the frozen penalty helped",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.903,
        "Firefly minus scalar q at K8, ρ = 0.75. Each mark averages three render seeds per sample count.",
        fontsize=10,
        color=MUTED,
    )
    ax.axvline(0, color=INK, lw=1)
    y = np.arange(20)[::-1]
    for j in range(0, 20, 4):
        ax.axhspan(y[j + 1] - 0.46, y[j] + 0.46, color="#f2f6f7")
    for s, m, c, l, off in (
        ("8", "o", TEAL, "8 spp", 0.14),
        ("32", "s", BRICK, "32 spp", -0.14),
        ("both", "D", INK, "Combined", 0),
    ):
        dx = [scene[F + "firefly", p, s] - scene[F + "scalar", p, s] for p in ids]
        ax.scatter(dx, y + off, s=28, marker=m, color=c, label=l, zorder=5)
    ax.set_yticks(y, ids)
    ax.tick_params(length=0, pad=8)
    ax.set_ylim(-0.7, 19.7)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.legend(
        frameon=False, ncol=3, bbox_to_anchor=(0.98, 1.01), loc="lower right", borderaxespad=0
    )
    ax.set_xlabel(
        "Δq     ← lower error with firefly                       lower error with scalar →",
        labelpad=14,
    )
    savefig(fig, out / "parents.png")


def font(size, bold=False):
    """Locate the registered typeface for crop labels."""
    path = (
        P(matplotlib.get_data_path())
        / "fonts/ttf"
        / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    )
    return ImageFont.truetype(str(path), size)


def pixels(x):
    """Apply the fixed display mapping and round to eight-bit RGB."""
    return np.rint(255 * display_rgb(x)).astype("uint8")


def crops(data, out):
    """Recreate selected case panels and record the pixels used for each comparison."""
    by = {
        (r["group"], r["case"], r["training_seed"]): r
        for r in rows(out / "per-case.csv.gz")
        if r["reference"] == "mean"
    }

    def image(group, case, seed=""):
        """Check the exact prediction digest for the requested fit before display."""
        r = by[
            group,
            case,
            "62026" if group.startswith(("1k-spatial/", "matched/1k-spatial/")) else seed,
        ]
        path = P(r["prediction"])
        check(path, r["archive_sha256"])
        with np.load(path, allow_pickle=False) as f:
            a = f[r["array"]]
        assert digest(a) == r["prediction_sha256"]
        return a

    diffs = defaultdict(dict)
    for r in rows(out / "paired.csv.gz"):
        if (
            r["training_seed"] == "all"
            and r["reference"] == "mean"
            and r["contrast"] in (*CROPS, "f")
        ):
            diffs[r["contrast"]][r["case"]] = float(r["delta_q"])
    records = []
    for key, result in diffs.items():
        parents = sorted({k.split("/")[0] for k in result})
        means = {
            p: float(np.mean([v for k, v in result.items() if k.startswith(p + "/")]))
            for p in parents
        }
        selected = []
        for ascending in (True, False):
            f = min if ascending else max
            p = f(parents, key=means.get)
            case = f(sorted(k for k in result if k.startswith(p + "/")), key=result.get)
            selected.append((p, case))
        n = 6 if key == "f" else 2
        ncols = 5 if key == "f" else 6
        width = 32 + 184 * ncols
        sheet = Image.new("RGB", (width, 115 + n * 226 + 48), "white")
        draw = ImageDraw.Draw(sheet)
        title = (
            "Raw-only 1k  /  Spatial vs uniform"
            if key == "f"
            else CROPS[key][0] + "  /  Penalty comparison"
        )
        draw.text((20, 12), title, fill=INK, font=font(23, True))
        draw.text(
            (20, 48),
            "Lowest and highest parent Δq. Each panel uses the most directional case within that parent.",
            fill=MUTED,
            font=font(15),
        )
        heads = (
            ["Full reference", "Raw", "Uniform", "Spatial", "A/B mean"]
            if key == "f"
            else [
                "Full reference",
                "Raw",
                "One pass",
                "Scalar",
                "Pooled" if key.startswith("spatial") else "Firefly",
                "A/B mean",
            ]
        )
        for j, head in enumerate(heads):
            draw.text((20 + j * 184, 81), head, fill=INK, font=font(15, True))
        idx = 0
        for p, case in selected:
            raw = image("raw", case)
            target = data.targets(data.by_case[case])["mean"]
            if key == "f":
                triples = [
                    (s, [image(RU + "/single", case, str(s)), image(R + "/single", case, str(s))])
                    for s in SEEDS
                ]
                delta = np.mean(
                    [
                        ((v[-1] - target) @ LUMA) ** 2 - ((v[-2] - target) @ LUMA) ** 2
                        for _, v in triples
                    ],
                    axis=0,
                )
                yy, xx = np.unravel_index(np.argmax(abs(delta)), delta.shape)
                x0, y0 = int(np.clip(xx - 32, 0, 192)), int(np.clip(yy - 32, 0, 192))
                local = float(delta[yy, xx])
            else:
                v = [image(k, case) for k in CROPS[key][1:]]
                xx, yy, x0, y0, local = crop_box(v[1], v[2], target)
                triples = [(None, v)]
            for seed, images in triples:
                line = 107 + 226 * idx
                tag = (
                    f"{case}    ·    parent Δq {means[p]:+.5f}    ·    input Δq {result[case]:+.5f}"
                )
                if seed:
                    tag += f"    ·    training seed {seed}"
                draw.text(
                    (20, line), tag, fill=TEAL if means[p] < 0 else BRICK, font=font(15, True)
                )
                for col, a in enumerate([target, raw, *images, target]):
                    show = pixels(a)
                    if col:
                        show = show[y0 : y0 + 64, x0 : x0 + 64]
                    tile = Image.fromarray(show).resize(
                        (176, 176), Image.Resampling.NEAREST if col else Image.Resampling.LANCZOS
                    )
                    if not col:
                        # The overview is resized for display. Keep crop selection in original
                        # pixel coordinates and scale only the drawn rectangle.
                        coords = tuple(int(v * 176 / 256) for v in (x0, y0, x0 + 64, y0 + 64))
                        ImageDraw.Draw(tile).rectangle(coords, outline="#ffce61", width=2)
                    sheet.paste(tile, (20 + 184 * col, line + 27))
                    records.append(
                        dict(
                            contrast=key,
                            case=case,
                            seed=seed,
                            frame=heads[col],
                            parent_delta=means[p],
                            case_delta=result[case],
                            x=xx,
                            y=yy,
                            left=x0,
                            top=y0,
                            pixel_delta_squared_luma=local,
                            tile_sha256=digest(np.asarray(tile)),
                            sheet=f"crops-{key}.png",
                            sheet_x=20 + 184 * col,
                            sheet_y=line + 27,
                        )
                    )
                idx += 1
        draw.text(
            (20, 112 + 226 * n),
            "64 × 64 crops at the largest absolute change in squared luminance error. Fixed Reinhard and sRGB.",
            fill=MUTED,
            font=font(14),
        )
        sheet.save(out / f"crops-{key}.png")
    assert len(records) == 66
    table(out / "crops.csv", records)
    for r in records:
        x, y = r["sheet_x"], r["sheet_y"]
        with Image.open(out / r["sheet"]) as z:
            assert digest(np.asarray(z.crop((x, y, x + 176, y + 176)))) == r["tile_sha256"]


def timing(out):
    """Plot replay timings with a separate layout for the single-scene pilot."""
    from .timing import KEYS, RAW

    a = [r for r in rows(out / "timing/scenes.csv") if r["reference"] == "mean"]
    values = {(r["parent"], r["key"]): r for r in a}
    parents = sorted({r["parent"] for r in a})
    if len(parents) == 1:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.3))
    fig.subplots_adjust(left=0.205, right=0.93, bottom=0.21, top=0.76, wspace=0.12)
    fig.text(
        0.035,
        0.908,
        "Raw 32 spp budget   /   Which scenes fit?",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.847,
        "Each cell compares one 8 spp pipeline with the same parent’s interleaved raw anchor.",
        fontsize=11,
        color=MUTED,
    )
    from matplotlib.colors import ListedColormap

    names = ["FFDNet\nonce", "K8\nscalar", "K8\nfirefly", "OIDN\nonce", "OptiX\nonce"]
    for j, (ax, title, field, scale) in enumerate(
        zip(
            axes,
            ("Extra time  ·  ms", "Extra RGB RMSE  ·  × 1,000"),
            ("delta_total_s", "delta_rgb_rmse"),
            (1000, 1000),
        )
    ):
        v = np.array([[float(values[p, k][field]) * scale for k in KEYS[1:]] for p in parents])
        ax.imshow(v > 0, aspect="auto", vmin=0, vmax=1, cmap=ListedColormap(["#d9eee9", "#f8ded1"]))
        for y, x in np.ndindex(v.shape):
            ax.text(
                x,
                y,
                format(v[y, x], "+.1f" if not j else "+.2f"),
                ha="center",
                va="center",
                fontsize=9,
                color=BRICK if v[y, x] > 0 else TEAL,
            )
        ax.set_yticks(range(len(parents)), parents if not j else [""] * len(parents))
        ax.set_xticks(range(5), names)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.tick_params(length=0, pad=6)
    fig.text(
        0.035,
        0.054,
        "Green meets the target. Orange misses it. A joint hit needs both cells green. Time uses medians and error uses means.",
        fontsize=10,
        color=MUTED,
    )
    savefig(fig, out / "budget.png")


def main(split):
    """Write split-specific figures and fingerprint the crop ledger and images."""
    data = Reader(split)
    out = REP / split
    forest(out)
    crops(data, out)
    timing(out)
    records = hashes([*(out.glob("*.png")), out / "crops.csv"])
    write(out / "figures.json", records)
    print("Figure and raster checks", len(records), split)


if __name__ == "__main__":
    main(sys.argv[1])
