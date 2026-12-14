"""Figures from the verified supplementary tables and matched linear crops."""

import os
import sys
from pathlib import Path

import numpy as np

from admmdenoising.studies.bright_dark_errors.metrics import crop_box, display_rgb

from .data import check, digest, immutable, load, read_json, read_rows, sha256, targets, verify
from .sweep_design import OUT, PLAN, REFS, SEEDS, WORK
from .sweep_grid import GROUPS, Grid, code

os.environ["MPLCONFIGDIR"] = str((WORK / "mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from PIL import Image

INK, MUTED, BG, RULE = "#172d40", "#475e70", "#fbfbf9", "#d9e0e4"
COL = {"O": "#6c7881", "S": "#244f86", "F": "#bb4c1d", "P": "#007462", "H": "#78518c"}
PALETTE = LinearSegmentedColormap.from_list(
    "gain", ["#a03816", "#f4bea8", "#f8f8f4", "#a5dcd0", "#00634f"]
)
NAMES = {"O": "One pass", "S": "Scalar", "F": "Firefly", "P": "Pooled", "H": "Shuffled"}
LABEL = {
    "RU": "Raw · uniform",
    "RS": "Raw · spatial",
    "MU": "Mixed · uniform",
    "MS": "Mixed · spatial",
}
PAIRS = ["S-O", "F-S", "P-S", "F-O", "P-O"]
DESC = [
    "Scalar vs once",
    "Firefly vs scalar",
    "Pooled vs scalar",
    "Firefly vs once",
    "Pooled vs once",
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.size": 10.5,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
    }
)


def heading(fig, title, subtitle):
    """Place the title and subtitle in fixed figure coordinates."""
    fig.text(0.035, 0.965, title, va="top", fontsize=17, weight="bold")
    fig.text(0.035, 0.902, subtitle, va="top", fontsize=10.8, color=MUTED)


def finish(fig, name, dest):
    """Stage the rendered plot and record its identity for later checks."""
    tmp = WORK / ("plot-" + name + ".png")
    fig.savefig(tmp, dpi=145, metadata={"Software": "E09 supplementary CPU evaluation"})
    plt.close(fig)
    p = dest / (name + ".png")
    if p.exists():
        verify(tmp, sha256(p))
    else:
        tmp.replace(p)
    with Image.open(p) as image:
        image.verify()
    return p


def sweep(grid, means, chosen, dest):
    """Plot error across the penalty grid and mark the selected settings."""
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.4))
    heading(
        fig,
        "Does a common scalar setting favor a particular map?",
        "Development mean q  ·  lower is better  ·  rings mark each solver’s grid minimum  ·  ρ = 1 is historical",
    )
    for ax, g in zip(axs.flat, GROUPS, strict=True):
        ax.set_title(LABEL[g], fontsize=11)
        ax.grid(axis="y", color=RULE, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(means[code(g, "O")], color=COL["O"], ls="--", label="One pass", lw=1.5)
        for s, mark in zip("SFP", ("o", "^", "s"), strict=True):
            y = [means[code(g, s, c)] for c in grid.centers]
            ax.plot(grid.centers, y, color=COL[s], lw=2, label=NAMES[s], marker=mark, markersize=6)
            rho = chosen[g, s, -1]
            ax.scatter(
                [rho],
                [means[code(g, s, rho)]],
                marker="o",
                s=155,
                ec=COL[s],
                fc="none",
                lw=1.3,
                zorder=4,
            )
            if s != "P":
                ax.scatter([1], [means[code(g, s, 1)]], marker=mark, ec=COL[s], fc="none", lw=1.8)
        ax.set_xticks([*grid.centers, 1], [*map(str, grid.centers), "1"])
        ax.set_xlim(0.06, 1.06)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=0.17)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.805, bottom=0.115, wspace=0.23, hspace=0.38)
    return finish(fig, "grid", dest)


def forest(ax, y, row, color, offset=0):
    """Draw one gain estimate with its paired interval."""
    v, l, h = [float(row["q_gain" + suffix]) for suffix in ("", "_lo", "_hi")]
    ax.plot([l, h], [y + offset] * 2, c=color, lw=1.9, solid_capstyle="round")
    ax.scatter(v, y + offset, color=color, ec=BG, lw=0.65, s=40, zorder=3)


def base_axis(ax):
    """Mark zero gain as the common reference for the interval plots."""
    ax.axvline(0, lw=1, color=INK, alpha=0.65)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, lw=0.7)
    ax.tick_params(length=0, pad=6)


def matched(rows, means, choice, dest):
    """Compare algorithms at matched penalty settings for each training group."""
    fig, (ax, table) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    heading(
        fig,
        "What does the loop add to a single call?",
        "Gain in q vs one pass (%)  ·  positive favors the loop  ·  95% paired parent intervals at the scalar-selected ρ",
    )
    base_axis(ax)
    labels = []
    for i, g in enumerate(GROUPS):
        y = 3 - i
        c = choice[g, "S", -1]
        labels.append(f"{LABEL[g]}\nρ = {c:g}")
        for j, s in enumerate("SFP"):
            forest(ax, y, rows[f"matched/{g}/{s}-O"], COL[s], 0.2 - 0.2 * j)
        for j, s in enumerate("OSFP"):
            v = means[code(g, s, None if not j else c)]
            table.text(
                j, y, f"{v:.4f}", color=COL[s], ha="center", va="center", fontsize=12, weight="bold"
            )
        if y:
            table.axhline(y - 0.5, color=RULE, linewidth=1)
    for j, s in enumerate("OSFP"):
        table.text(j, 3.58, NAMES[s], ha="center", va="center", fontsize=11, color=COL[s])
    ax.set_yticks([3, 2, 1, 0], labels)
    for a in (ax, table):
        a.set_ylim(-0.55, 3.79)
    table.set_xlim(-0.5, 3.5)
    table.axis("off")
    ax.set_xlabel("Change in q  ·  gain (%)")
    fig.text(0.77, 0.79, "Scene-balanced mean q", ha="center", weight="bold")
    fig.subplots_adjust(left=0.145, right=0.98, top=0.79, bottom=0.14, wspace=0.12)
    return finish(fig, "matched", dest)


def interactions(grid, rows, dest):
    """Plot how training distribution and conditioning change loop effects."""
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 7.3), sharex=True)
    heading(
        fig,
        "How mixed training changes the benefit of iteration and weighting",
        "Mixed gain minus raw-only gain (percentage points)  ·  positive favors mixed training  ·  paired 95% intervals",
    )
    for i, (name, group) in enumerate([("Uniform", "MU-RU"), ("Spatial", "MS-RS")]):
        for j, comp in enumerate([["S-O", "F-O", "P-O"], ["F-S", "P-S"]]):
            ax = axs[i, j]
            ax.set_title(name + ("  ·  loop vs once" if not j else "  ·  W vs scalar"), fontsize=11)
            base_axis(ax)
            for z, rho in enumerate([*grid.centers, 1]):
                pol = "historical" if rho == 1 else "fixed-" + str(rho)
                for t, pair in enumerate(comp):
                    if rho == 1 and pair.startswith("P"):
                        continue
                    forest(
                        ax,
                        z,
                        rows[f"{pol}/{group}/{pair}"],
                        COL[pair[0]],
                        0.19 * (len(comp) / 2 - 0.5 - t),
                    )
            ax.set_ylim(-0.45, len(grid.centers) + 0.5)
            ax.set_yticks(
                range(len(grid.centers) + 1), ["ρ " + str(c) for c in grid.centers] + ["1 (old)"]
            )
    for s in "SFP":
        axs[0, 0].plot([], [], c=COL[s], marker="o", ls="-", label=NAMES[s])
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.80, bottom=0.12, hspace=0.37, wspace=0.27)
    return finish(fig, "interactions", dest)


def heat(ax, x, cols, ylabels, limit, decimals=1):
    """Color signed values symmetrically and annotate with the original magnitudes."""
    ax.imshow(np.clip(x, -limit, limit), aspect="auto", cmap=PALETTE, vmin=-limit, vmax=limit)
    for (i, j), v in np.ndenumerate(x):
        text = "—" if not np.isfinite(v) else format(v, f"+.{decimals}f").replace("-", "−")
        ax.text(
            j,
            i,
            text,
            color="white" if abs(v) > 0.8 * limit else INK,
            ha="center",
            va="center",
            fontsize=10,
        )
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(length=0, pad=5)
    ax.xaxis.tick_top()


def diagnostics(source, dest):
    """Show regional tradeoffs and variation across training seeds."""
    artifacts = {
        (r["contrast"], r["metric"]): float(r["change_pct"]) if r["change_pct"] else np.nan
        for r in read_rows(source / "artifact-effects.csv.gz")
        if r["spp"] == "both" and r["reference"] == "mean" and r["contrast"].startswith("matched/")
    }
    metrics = [
        "q",
        "rgb_rmse",
        "dim_rmse",
        "persistent_pos",
        "new_pos",
        "excess_pos",
        "highlight_mae",
        "lost_highlights",
    ]
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.4))
    heading(
        fig,
        "Which apparent gains carry local costs?",
        "Reductions (%) at each scalar-selected ρ  ·  green favors the first method  ·  colors saturate at ±25%, labels show actual values",
    )
    for ax, g in zip(axs.flat, GROUPS, strict=True):
        ax.set_title(LABEL[g], pad=12, fontsize=12)
        z = np.array([[-artifacts[f"matched/{g}/{pair}", m] for m in metrics] for pair in PAIRS])
        heat(
            ax,
            z,
            [
                "q",
                "RGB",
                "Dim",
                "Persist\nbright",
                "New\nbright",
                "Bright\nexcess",
                "High\nMAE",
                "High\nlost",
            ],
            DESC,
            25,
        )
    fig.subplots_adjust(left=0.119, right=0.989, top=0.755, bottom=0.05, hspace=0.62, wspace=0.35)
    p = finish(fig, "tradeoffs", dest)
    seeds = {
        r["contrast"]: r
        for r in read_rows(source / "seed-consistency.csv.gz")
        if r["metric"] == "q_gain" and r["spp"] == "both" and r["reference"] == "mean"
    }
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))
    heading(
        fig,
        "Do the three training seeds agree?",
        "Gain in q (%)  ·  same scalar-selected ρ within each group  ·  green favors the first method  ·  colors saturate at ±15%",
    )
    for ax, g in zip(axs.flat, GROUPS, strict=True):
        ax.set_title(LABEL[g], pad=9, fontsize=12)
        z = np.array(
            [
                [float(seeds[f"matched/{g}/{pair}"]["seed_" + str(s)]) for s in SEEDS]
                for pair in PAIRS
            ]
        )
        heat(ax, z, list(map(str, SEEDS)), DESC, 15, 2)
    fig.subplots_adjust(left=0.14, right=0.986, top=0.77, bottom=0.055, hspace=0.48, wspace=0.45)
    return [p, finish(fig, "seeds", dest)]


def held(rows, dest):
    """Compare full-data choices with choices made without the scored scene."""
    fig, axs = plt.subplots(2, 2, figsize=(11.3, 7), sharex=True)
    heading(
        fig,
        "Does tuning on nine parents transfer to the tenth?",
        "Gain in q (%)  ·  positive favors the first method  ·  matched W uses the scalar choice  ·  optimized W gets its own choice",
    )
    for ax, g in zip(axs.flat, GROUPS, strict=True):
        ax.set_title(LABEL[g], pad=9, fontsize=11)
        base_axis(ax)
        pairs = [
            ("matched", "S-O"),
            ("matched", "F-S"),
            ("matched", "P-S"),
            ("optimized", "F-S"),
            ("optimized", "P-S"),
        ]
        for j, (pol, op) in enumerate(pairs):
            k = f"{pol}/{g}/{op}"
            x = [float(rows[tag + k]["q_gain"]) for tag in ("", "held-")]
            ax.plot(x, [4 - j, 4 - j], lw=2, color="#94a2aa")
            ax.scatter(x[0], 4 - j, marker="o", ec=COL["S"], s=75, fc=BG, lw=1.6, zorder=3)
            ax.scatter(x[1], 4 - j, marker="x", color=COL["F"], s=46, lw=2, zorder=4)
        ax.set_yticks(
            range(4, -1, -1),
            [
                "Scalar vs once",
                "Firefly · matched",
                "Pooled · matched",
                "Firefly · optimized",
                "Pooled · optimized",
            ],
        )
        ax.set_ylim(-0.5, 4.5)
    a = axs[0, 0]
    a.plot([], [], marker="o", mfc=BG, mec=COL["S"], lw=0, label="Full development")
    a.plot([], [], marker="x", color=COL["F"], lw=0, label="Held-out parents")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", frameon=False, ncol=2)
    fig.subplots_adjust(left=0.155, right=0.973, top=0.80, bottom=0.125, hspace=0.34, wspace=0.56)
    return finish(fig, "held-out", dest)


def placement(rows, rho, dest):
    """Contrast aligned and permuted maps at the chosen penalty."""
    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    heading(
        fig,
        "Does placement matter for mixed spatial FFDNet?",
        f"ρ = {rho:g}  ·  gain in q (%)  ·  five permutations per observation  ·  95% paired parent intervals",
    )
    base_axis(ax)
    for y, op in enumerate(("F-H", "H-S", "F-S")):
        r = rows["shuffle/MS/" + op]
        forest(ax, y, r, COL[op[0]])
        ax.text(
            1.03,
            y,
            format(float(r["q_gain"]), "+.2f") + "%",
            va="center",
            transform=ax.get_yaxis_transform(),
            weight="bold",
            color=COL[op[0]],
        )
    ax.set_yticks([0, 1, 2], ["Correct vs shuffled", "Shuffled vs scalar", "Correct vs scalar"])
    ax.set_ylim(-0.48, 2.48)
    ax.set_xlabel("Positive favors the first method")
    fig.subplots_adjust(left=0.215, right=0.87, top=0.735, bottom=0.18)
    return finish(fig, "placement", dest)


def example(grid, g, s, c):
    """Selection is based on normalized error over the full frame, never crop appearance."""
    gap = (grid.data[code(g, s, c)] - grid.data[code(g, "S", c)])[0, ..., 0].reshape(3, 60)
    mean = gap.mean(0)
    order = sorted(range(60), key=lambda i: (mean[i], grid.dev[i]["case"]))
    for label, rank in (("Best", 0), ("Typical", 29), ("Worst", 59)):
        idx = order[rank]
        z = min(range(3), key=lambda j: (abs(gap[j, idx] - mean[idx]), SEEDS[j]))
        yield label, rank, grid.dev[idx], SEEDS[z], mean[idx], gap[z, idx]


def crops(grid, choice, dest):
    """Render registered examples with matched crops and error views."""
    from .models import PAIRS
    from .sweep_cpu import read_job
    from .sweep_design import original
    from .sweep_export import save
    from .sweep_preflight import archived

    lock = sha256(OUT / "inference.json")
    ledgers = {tag: read_json(original(tag + ".json")) for tag in PAIRS}
    outputs, ledger = [], []
    palette = plt.get_cmap("magma")
    for g, (dist, arm) in GROUPS.items():
        c = choice[g, "S", -1]
        for s in "FP":
            fig, axs = plt.subplots(6, 6, figsize=(11, 12.2))
            title = f"{LABEL[g]}   /   {NAMES[s]} vs scalar at ρ = {c:g}"
            fig.text(0.035, 0.977, title, va="top", fontsize=17, weight="bold")
            fig.text(
                0.035,
                0.944,
                "64 × 64 crops  ·  top rows in display RGB  ·  bottom rows show absolute linear RGB error",
                va="top",
                fontsize=11,
                color=MUTED,
            )
            fig.subplots_adjust(
                left=0.032, right=0.968, top=0.866, bottom=0.112, wspace=0.034, hspace=0.048
            )
            for j, name in enumerate(
                ["Noisy", "A/B mean", "One pass", "Scalar", "Firefly", "Pooled"]
            ):
                fig.text(
                    axs[0, j].get_position().x0 + 0.075,
                    0.905,
                    name,
                    weight="bold",
                    ha="center",
                    fontsize=11,
                )
            for i, (label, rank, e, seed, avg, delta) in enumerate(example(grid, g, s, c)):
                tag = dist + "-" + str(seed)
                old = archived(tag, e, ledgers)[1]
                data = read_job(e, tag, c, False, lock)[2]
                y = load(e, "dev-v2")["beauty"]
                t = targets(e, "dev-v2")["mean"]
                images = [
                    y,
                    t,
                    old[arm + "-single"],
                    *[data[arm + "-" + n] for n in ("scalar", "firefly", "pooled")],
                ]
                x, ypos, x0, y0, change = crop_box(images[3], images[4 if s == "F" else 5], t)
                box = np.s_[y0 : y0 + 64, x0 : x0 + 64]
                top = axs[2 * i, 0].get_position().y1 - i * 0.026
                fig.text(
                    0.039,
                    top + 0.007,
                    f"{label}    {e['case']}    ·    seed {seed}    ·    Δq over seeds {avg:+.5f}    ·    shown seed {delta:+.5f}",
                    fontsize=10,
                    weight="bold",
                )
                log = dict(
                    group=g,
                    focus=s,
                    rho=c,
                    classification=label,
                    rank=rank + 1,
                    case=e["case"],
                    training_seed=seed,
                    seed_mean_delta=avg,
                    shown_delta=delta,
                    x=x,
                    y=ypos,
                    x0=x0,
                    y0=y0,
                    luma_squared_delta=change,
                )
                for j, im in enumerate(images):
                    d = display_rgb(im)
                    a = abs(im.astype(float) - t).mean(2)
                    error_tile = palette(np.clip(a[box] / 0.05, 0, 1))[..., :3]
                    for off, panel in enumerate([d[box], d if j == 1 else error_tile]):
                        ax = axs[2 * i + off, j]
                        pos = ax.get_position()
                        ax.set_position([pos.x0, pos.y0 - i * 0.026, pos.width, pos.height])
                        ax.imshow(panel, interpolation="nearest")
                        ax.axis("off")
                        if off and j == 1:
                            ax.add_patch(
                                Rectangle(
                                    (x0 - 0.5, y0 - 0.5), 64, 64, ec="#48ffd2", fc="none", lw=1.15
                                )
                            )
                    name = ("raw", "ref", "once", "scalar", "firefly", "pooled")[j]
                    log[name + "_sha256"] = digest(im)
                    log[name + "_crop_mae"] = float(a[box].mean())
                    # Preserve the exact displayed pixels as a separate check from the linear
                    # arrays used to select the example.
                    log[name + "_crop_display"] = digest(np.rint(d[box] * 255).astype("uint8"))
                ledger.append(log)
            # Absolute error scale is identical for every method, observation and panel.
            fig.text(
                0.03,
                0.025,
                "Reference thumbnail shows crop position. Error uses channel-mean |prediction − target|.",
                fontsize=9,
            )
            bar = fig.add_axes([0.687, 0.03, 0.273, 0.011])
            fig.colorbar(
                matplotlib.cm.ScalarMappable(
                    norm=matplotlib.colors.Normalize(0, 0.05), cmap=palette
                ),
                cax=bar,
                orientation="horizontal",
                ticks=[0, 0.01, 0.02, 0.03, 0.04, 0.05],
            )
            bar.tick_params(labelsize=8, pad=1, length=2)
            outputs.append(finish(fig, f"crop-{g}-{s}", dest))
    save(dest / "crops.csv", ledger)
    return outputs


def main(mode):
    """Build the requested figures from verified main and optional placement results."""
    preview = mode == "preview"
    source = OUT / "analysis"
    placed = mode == "placement"
    if preview:
        source = max(WORK.glob("preview-*"), key=lambda p: p.stat().st_mtime)
    dest = WORK / "figure-preview" if preview else OUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    grid = Grid(read_json(source / "summary.json")["centers"])
    choice = grid.fit()[0]
    rows = {
        r["contrast"]: r
        for r in read_rows((OUT / "placement" if placed else source) / "effects.csv")
    }
    if placed:
        panels = [placement(rows, choice["MS", "S", -1], dest)]
    else:
        means = {
            r["method"]: float(r["q"])
            for r in read_rows(source / "method-means.csv.gz")
            if r["training_seed"] == "mean" and r["spp"] == "both" and r["reference"] == "mean"
        }
        panels = [
            sweep(grid, means, choice, dest),
            matched(rows, means, choice, dest),
            interactions(grid, rows, dest),
            *diagnostics(source, dest),
            held(rows, dest),
        ]
        panels.extend(crops(grid, choice, dest))
    immutable(
        dest / ("placement.json" if placed else "figures.json"),
        dict(
            source=sha256(Path(__file__)),
            command=sys.orig_argv,
            selection=PLAN["visual_rule"],
            display="Unit exposure, per-channel Reinhard + sRGB. Reference is the A/B linear image mean.",
            error="Per-pixel mean absolute channel error, same magma scale clipped at 0.05 in every crop.",
            files={p.name: sha256(p) for p in panels},
        ),
    )
    print(len(panels), dest)


if __name__ == "__main__":
    main(sys.argv[1])
