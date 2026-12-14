"""Plot the registered raw-only comparison first, followed by within-model loop effects."""

import os
import sys
from pathlib import Path

import numpy as np

from .data import (
    ART,
    CFG,
    REPORT,
    check,
    digest,
    entries,
    immutable,
    read_json,
    read_rows,
    sha256,
    verify,
)
from .tables import table

os.environ["MPLCONFIGDIR"] = str((ART / "mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

INK = "#172f44"
GREY = "#53687a"
TEAL = "#00695e"
BURNT = "#a63e12"
BG = "#f9faf8"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": GREY,
        "xtick.color": GREY,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.size": 11,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    }
)


def finish(fig, name):
    """Save the figure and return its dimensions and digest."""
    out = REPORT / (name + ".png")
    tmp = ART / (name + "-plot.png")
    fig.savefig(tmp, dpi=150, metadata={"Software": "E09 paired analysis"})
    plt.close(fig)
    if out.exists():
        verify(tmp, sha256(out))
    else:
        tmp.replace(out)
    with Image.open(out) as im:
        im.load()
        check(im.width >= 1400 and im.height >= 800 and len(set(im.getextrema())) > 1, "Figure")
        return dict(file=out.name, width=im.width, height=im.height, sha256=sha256(out))


def raw_plot():
    """Compare paired seeds under the raw-only training condition."""
    dev = entries("dev-v2")
    names = sorted({e["parent"] for e in dev})
    z = []
    observations = []
    for s in CFG["seeds"]:
        tag = "raw-only-" + str(s)
        r = read_json(REPORT / (tag + ".json"))
        replay = read_json(REPORT / ("replay-" + tag + ".json"))
        check(replay["replayed"] == 1080, tag)
        x = []
        for e in dev:
            d = ART / "development" / tag / e["case"]
            verify(d / "receipt.json", r["receipts"][e["case"]])
            verify(d / "case.json", read_json(d / "receipt.json")["record_sha256"])
            q = {
                a["key"]: a["q"]
                for a in read_json(d / "case.json")["scores"]
                if a["reference"] == "mean"
            }
            x.append([q[c + "-single"] for c in CFG["arms"]])
        observations.append(x)
        z.append(np.diff(np.array(x).reshape(10, 6, 2).mean(1), axis=1).ravel())
    array = np.column_stack([*z, np.mean(z, axis=0)])
    array = np.vstack([array, array.mean(0)])
    check(
        array.shape == (11, 4) and sum(array[-1, :3] < 0) == 1 and (array[:-1, -1] < 0).all(),
        "Raw evidence",
    )
    table(
        "raw-only-parents.csv",
        (
            dict(
                parent=name,
                **{str(s): float(v) for s, v in zip(CFG["seeds"] + ["mean"], values, strict=True)},
            )
            for name, values in zip(names + ["Mean"], array, strict=True)
        ),
    )
    fig = plt.figure(figsize=(11.2, 8.1))
    fig.text(
        0.055,
        0.94,
        "E09     /     RAW-ONLY TRAINING     /     ONE PASS",
        color=TEAL,
        weight="bold",
        size=10,
    )
    fig.text(
        0.055, 0.882, "One training seed drives the average improvement", weight="bold", size=19
    )
    fig.text(
        0.055,
        0.836,
        "Spatial minus uniform q on development. Lower q means less error relative to the noisy input.",
        size=11.5,
        color=GREY,
    )
    ax = fig.add_axes([0.302, 0.145, 0.644, 0.60])
    color = LinearSegmentedColormap.from_list("pair", ["#00665c", "#e8eeeb", "#fff6eb", "#b64814"])
    ax.imshow(array, aspect="auto", cmap=color, vmin=-0.55, vmax=0.55, interpolation="none")
    ax.set_xticks(
        range(4), ["Seed 62026", "Seed 62027", "Seed 62028", "Seed mean"], size=11, weight="bold"
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(11), [s.replace("-", " ").capitalize() for s in names] + ["Parent mean"], size=11
    )
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.tick_params(length=0, pad=9)
    for i, j in np.ndindex(array.shape):
        v = array[i, j]
        ax.text(
            j,
            i,
            f"{v:+.4f}".replace("-", "−"),
            ha="center",
            va="center",
            color="white" if v < -0.345 or v > 0.45 else (TEAL if v < 0 else BURNT),
            weight="bold" if i == 10 or j == 3 else "normal",
            size=11,
        )
    for n in range(10):
        ax.axhline(n + 0.5, color=BG, lw=3 if n == 9 else 1)
    for n in range(3):
        ax.axvline(n + 0.5, color=BG, lw=4 if n == 2 else 1)
    fig.text(
        0.055,
        0.082,
        "Negative values favor spatial conditioning.",
        weight="bold",
        color=TEAL,
        size=10.5,
    )
    fig.text(
        0.492,
        0.082,
        "Positive values favor uniform conditioning.",
        weight="bold",
        color=BURNT,
        size=10.5,
    )
    fig.text(
        0.055,
        0.042,
        "Each parent contributes three repeats at 8 spp and three at 32 spp. The target is the mean of A and B.",
        color=GREY,
        size=10,
    )
    return finish(fig, "raw-only-seeds")


def loops_plot():
    """Show how iteration changes error within each trained model."""
    effects = {
        r["contrast"]: r
        for r in read_rows(REPORT / "effects.csv")
        if r["reference"] == "mean"
        and r["spp"] == "both"
        and r["training_seed"] in ("mean", "frozen")
    }
    artifacts = {
        (r["contrast"], r["metric"]): r
        for r in read_rows(REPORT / "artifact-effects.csv")
        if r["reference"] == "mean" and r["spp"] == "both"
    }
    groups = ["raw-only-uniform", "raw-only-spatial", "mixed-uniform", "mixed-spatial", "frozen"]
    labels = [
        "Raw-only, uniform",
        "Raw-only, spatial",
        "Mixed, uniform",
        "Mixed, spatial",
        "Frozen, uniform",
    ]
    selected = [m + "/firefly vs " + m + "/single" for m in groups]
    fig = plt.figure(figsize=(12, 6.6))
    fig.text(
        0.045,
        0.93,
        "E09     /     ADMM     /     SAME MODEL AND CONDITIONING",
        size=10,
        color=TEAL,
        weight="bold",
    )
    fig.text(
        0.045,
        0.856,
        "What changes when the firefly loop replaces one pass?",
        weight="bold",
        size=19,
    )
    fig.text(
        0.045,
        0.795,
        "Points show development estimates. Lines show 95% intervals from 10,000 paired parent resamples.",
        size=11,
        color=GREY,
    )
    for idx, (left, label, sub) in enumerate(
        [
            (0.231, "Relative RGB error", "Δq"),
            (0.501, "Dim luminance error", "ΔRMSE × 1,000"),
            (0.768, "New bright outliers", "Δpixels over 60 inputs"),
        ]
    ):
        ax = fig.add_axes([left, 0.221, 0.194, 0.438])
        arr = []
        for k in selected:
            if idx == 0:
                r = effects[k]
                values = [float(r["q_" + x]) for x in ("delta", "lo", "hi")]
            else:
                r = artifacts[k, ("", "dim_rmse", "new_pos")[idx]]
                values = [float(r[x]) * (1000 if idx == 1 else 1) for x in ("delta", "lo", "hi")]
            arr.append(values)
        ax.set_title(label + "\n" + sub, fontsize=10.8, pad=11, weight="bold", color=INK)
        ax.axvline(0, color="#748899", lw=1.25, ls="--")
        ax.axhspan(3.56, 4.44, color="#e8eef0")
        for i, (v, lo, hi) in enumerate(arr):
            c = TEAL if v < 0 else BURNT
            ax.plot([lo, hi], [i, i], color=c, lw=2.5, solid_capstyle="round")
            ax.scatter([v], [i], color=c, edgecolor=BG, s=85, linewidth=1.4, zorder=3)
        ax.set_ylim(4.57, -0.57)
        ax.set_yticks(range(5), labels if idx == 0 else [""] * 5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(length=0, pad=8, labelsize=10.5)
        ax.grid(axis="x", lw=0.55, color="#ccd7d9")
        ax.set_axisbelow(True)
    fig.text(
        0.045,
        0.104,
        "Negative values favor the loop. Positive values favor one pass.",
        size=11,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.052,
        "K = 8. Trained rows use ρ = 1 and average three training seeds. The archived frozen row uses ρ = 0.75.",
        size=10.2,
        color=GREY,
    )
    return finish(fig, "loop-effects")


def training_plot():
    """Plot per-update training losses from the recorded optimization traces."""
    values = {}
    for r in read_rows(REPORT / "losses.csv.gz"):
        k = r["distribution"], r["conditioning"], int(r["training_seed"])
        values.setdefault(k, []).append(float(r["loss"]))
    check(len(values) == 12 and all(len(v) == 1000 for v in values.values()), "Loss coverage")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 6.0), sharey=True)
    fig.subplots_adjust(left=0.106, right=0.96, bottom=0.214, top=0.707, wspace=0.15)
    fig.text(
        0.052,
        0.92,
        "E09     /     TRAINING     /     FULL 256 × 256 FRAMES",
        color=TEAL,
        weight="bold",
        size=10,
    )
    fig.text(0.052, 0.83, "Encoded L1 loss during the 1,000 fixed updates", weight="bold", size=19)
    for ax, d, title in zip(axes, CFG["distributions"], ["Raw-only", "Mixed inputs"]):
        for arm, col in zip(CFG["arms"], [INK, BURNT]):
            # Average consecutive blocks of 50 updates within each
            # seed before comparing training curves.
            ys = np.array([values[d, arm, s] for s in CFG["seeds"]]).reshape(3, 20, 50).mean(2)
            x = np.arange(50, 1001, 50)
            ax.fill_between(x, ys.min(0), ys.max(0), color=col, alpha=0.105, lw=0)
            ax.plot(x, ys.mean(0), label=arm.capitalize(), lw=2.2, color=col)
        ax.set_title(title, size=12.3, weight="bold", loc="left", color=INK)
        ax.grid(axis="y", color="#c9d5d5", lw=0.7)
        ax.set_xticks([50, 250, 500, 750, 1000])
        ax.set_xlabel("Final update in block")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Mean encoded L1")
    axes[1].legend(frameon=False, loc="upper right", fontsize=10)
    fig.text(
        0.052,
        0.055,
        "Lines average 50-update blocks across seeds. Shading spans the three seeds. No checkpoint selection used these losses.",
        size=10,
        color=GREY,
    )
    return finish(fig, "training-loss")


if __name__ == "__main__":
    figs = [raw_plot(), training_plot()]
    if sys.argv[1] == "full":
        figs.append(loops_plot())
        immutable(
            REPORT / "figures.json",
            dict(
                figures=figs,
                source=sha256(Path(__file__)),
                matplotlib=matplotlib.__version__,
                data={
                    n: sha256(REPORT / n)
                    for n in (
                        "raw-only-parents.csv",
                        "losses.csv.gz",
                        "effects.csv",
                        "artifact-effects.csv",
                    )
                },
            ),
        )
    print(figs)
