"""Exploratory E06 audit displays. Extreme examples are descriptive, never selections."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from admmdenoising.studies.pooled_variance.metrics import save_csv
from admmdenoising.studies.sample_statistics.engine import digest

from .plan import (
    ART,
    AUDIT,
    CFG,
    REPORT,
    cases,
    load,
    read_json,
    require,
    sha256,
    verify_lock,
    write_json,
)
from .verify import read

LABELS = {
    "oidn": "Guided OIDN",
    "oidn-rgb": "Color OIDN",
    "1k-spatial": "Spatial 1k",
    "1k-uniform": "Uniform 1k",
    "frozen": "Frozen FFDNet",
    "bm3d": "BM3D",
    "drunet": "DRUNet",
    "optix": "OptiX",
}
INK = "#143342"
GOOD = "#00786f"
BAD = "#b04b20"


def export(fig, name):
    """Save the plot and return its digest for the figure index."""
    path = REPORT / (name + ".png")
    temp = path.with_suffix(".pending.png")
    fig.savefig(temp, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    temp.replace(path)
    return sha256(path)


def forest(adapters):
    """Plot interval estimates for the three registered transfer questions."""
    data = {
        r["contrast"]: r
        for r in read(REPORT / "three-claims.csv")
        if r["split"] == AUDIT and r["spp"] == "0" and r["reference"] == "mean"
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 2 + 0.47 * len(adapters)), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.74, bottom=0.19, wspace=0.21)
    fig.text(
        0.04,
        0.93,
        "Eight calls on the same 20 audit parents",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.86,
        "Relative RMSE gain (%)   •   paired 95% parent intervals   •   right of zero favors the first method",
        color=INK,
        fontsize=11,
    )
    for ax, tag, head in zip(
        axes,
        ("iteration", "weighting", "net"),
        ("Scalar vs one call", "Pooled vs scalar", "Pooled vs one call"),
    ):
        ax.set_title(head, fontsize=12, weight="bold", color=INK, pad=13)
        ax.axvline(0, color="#7e9397", lw=1)
        for i, m in enumerate(adapters):
            r = data[f"matched/{m}/k8/{tag}"]
            mean, lo, hi = [float(r[key]) for key in ("gain_q", "lo_gain_q", "hi_gain_q")]
            color = GOOD if mean >= 0 else BAD
            ax.plot([lo, hi], [i, i], color=color, lw=2.5, solid_capstyle="round")
            ax.plot(mean, i, "o", mfc="white" if lo <= 0 <= hi else color, mec=color, ms=7, mew=1.7)
        ax.set_yticks(np.arange(len(adapters)), [LABELS[m] for m in adapters])
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e8edef")
        ax.spines[:].set_visible(False)
        ax.margins(x=0.1, y=0.1)
    axes[0].invert_yaxis()
    fig.text(
        0.04,
        0.038,
        "Each column uses its own scale. Open circles mark intervals spanning zero. "
        "Only spatial 1k and guided OIDN represent their families.",
        fontsize=9.4,
        color=INK,
    )
    return export(fig, "three-claims")


def parent_map(adapters):
    """Show how paired effects vary by parent scene and adapter."""
    rows = [
        r
        for r in read(REPORT / "by-group.csv.gz")
        if r["split"] == AUDIT
        and r["scope"] == "parent"
        and r["reference"] == "mean"
        and r["spp"] == "0"
        and r["contrast"].endswith("/k8/weighting")
    ]
    order = sorted({(e["family"], e["parent"]) for e in cases(AUDIT)})
    v = {(r["name"], r["contrast"].split("/")[1]): float(r["gain_q"]) for r in rows}
    z = np.array([[v[p, m] for m in adapters] for _, p in order])
    fig, ax = plt.subplots(figsize=(12, 8.9))
    fig.subplots_adjust(top=0.81, bottom=0.09, left=0.25, right=0.97)
    lim = max(float(np.abs(z).max()), 1)
    colors = LinearSegmentedColormap.from_list("wt", [BAD, "#fbfbf7", GOOD])
    ax.imshow(z, vmin=-lim, vmax=lim, cmap=colors, aspect="auto")
    ax.set_yticks(range(len(order)), [p for _, p in order], color=INK)
    ax.set_xticks(
        range(len(adapters)), [LABELS[m].replace(" ", "\n", 1) for m in adapters], color=INK
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(z):
        if i and order[i][0] != order[i - 1][0]:
            ax.axhline(i - 0.5, color="#bfcdcf", lw=0.8)
        for j, t in enumerate(row):
            ax.text(
                j,
                i,
                f"{t:+.2f}",
                color="white" if abs(t) > 0.66 * lim else INK,
                va="center",
                ha="center",
                fontsize=9.7,
            )
    fig.text(0.04, 0.945, "Where do pooled weights help?", fontsize=18, color=INK, weight="bold")
    fig.text(
        0.04,
        0.905,
        "K8 gain in relative RMSE (%) over the same denoiser and scalar center. "
        "Each row averages three repeats at 8 and 32 spp.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.04,
        0.025,
        "Teal indicates lower error. Rust indicates higher error. "
        "Two parents per scene family limit family-level interpretation.",
        color=INK,
        fontsize=10,
    )
    return export(fig, "by-parent")


def examples(adapters):
    """Find extreme paired cases and display their archived predictions together."""
    records = {m: [] for m in adapters}
    for r in read(REPORT / "paired.csv.gz"):
        if (
            r["reference"] == "mean"
            and r["split"] == AUDIT
            and r["contrast"].endswith("/k8/weighting")
        ):
            records[r["model"]].append(r)
    labels = read_json(REPORT / "method-registry.json")["aliases"]
    entries = {e["case"]: e for e in cases(AUDIT)}
    records_out = []
    files = {}
    for m, rr in records.items():
        assert len(rr) == 120
        for label, r in (
            ("improvement", min(rr, key=lambda r: float(r["delta_q"]))),
            ("regression", max(rr, key=lambda r: float(r["delta_q"]))),
        ):
            delta = float(r["delta_q"])
            # An extreme example is meaningful only if it clears the
            # tie tolerance in the direction named by its label.
            if (label == "improvement" and delta >= -CFG["tie"]) or (
                label == "regression" and delta <= CFG["tie"]
            ):
                continue
            e = entries[r["case"]]
            bundle, targets = load(e)

            def get(model, key):
                """Read the selected model output from this case's locked archive."""
                f = ART / model / "locked" / e["case"]
                record = read_json(f / "record.json")
                (row,) = [row for row in record["results"] if row["method"] == labels[key]]
                with np.load(f / "arrays.npz") as arrays:
                    v = arrays[row["array"]]
                    assert digest(v) == row["prediction_sha256"]
                return v

            raw = bundle["beauty"]
            target = targets["mean"]
            scalar = get(m, f"matched/{m}/k8/scalar")
            pooled = get(m, f"matched/{m}/k8/pooled")
            images = [
                raw,
                get(m, m + "/single"),
                scalar,
                pooled,
                get("oidn", "oidn/single"),
                target,
            ]
            # Tile with the largest signed difference in mean squared linear RGB error.
            diff = (
                ((pooled - target) ** 2 - (scalar - target) ** 2)
                .mean(-1)
                .reshape(4, 64, 4, 64)
                .mean((1, 3))
            )
            idx = diff.argmin() if delta < 0 else diff.argmax()
            y, x = 64 * int(idx // 4), 64 * int(idx % 4)
            fig, axes = plt.subplots(2, 6, figsize=(14, 5.6))
            fig.subplots_adjust(
                top=0.8, bottom=0.075, left=0.02, right=0.99, wspace=0.06, hspace=0.10
            )
            for j, (im, title) in enumerate(
                zip(
                    images,
                    (
                        "Raw",
                        "One call",
                        "Scalar K8",
                        "Pooled K8",
                        "Guided OIDN once",
                        "Mean of A and B",
                    ),
                )
            ):
                view = np.power(np.maximum(0, im) / (1 + np.maximum(0, im)), 1 / 2.2)
                axes[0, j].imshow(view)
                axes[0, j].add_patch(
                    plt.Rectangle((x - 0.5, y - 0.5), 64, 64, lw=1, ec="#ffcc6b", fc="none")
                )
                axes[1, j].imshow(view[y : y + 64, x : x + 64], interpolation="nearest")
                axes[0, j].set_title(title, fontsize=10, color=INK, weight="bold")
                for a in axes[:, j]:
                    a.axis("off")
            fig.text(
                0.02,
                0.943,
                f"{LABELS[m]}   /   {e['parent']}   /   {e['spp']} spp, repeat {e['repeat']}",
                fontsize=16,
                weight="bold",
                color=INK,
            )
            fig.text(
                0.02,
                0.887,
                f"Largest observed {label} in q for pooled vs scalar at K8   •   Δq {delta:+.5f}   •   "
                f"center ρ = {r['rho']}",
                fontsize=11,
                color=GOOD if delta < 0 else BAD,
            )
            fig.text(
                0.02,
                0.025,
                "All panels share unit exposure, x/(1+x) and display gamma 2.2. "
                "The crop shows the 64 × 64 tile with the largest MSE change in this direction.",
                fontsize=9,
                color=INK,
            )
            name = m + "-" + label
            files[name] = export(fig, name)
            records_out.append(
                dict(
                    model=m,
                    case=e["case"],
                    label=label,
                    rho=r["rho"],
                    delta_q=delta,
                    x=x,
                    y=y,
                    width=64,
                    filename=name + ".png",
                    sha256=files[name],
                )
            )
    save_csv(REPORT / "examples.csv", records_out)
    return files


def main():
    """Render the transfer plots for the models admitted by the verified lock."""
    lock = verify_lock()
    models = [m for m in CFG["representatives"].values() if m in lock["supported"]]
    order = models + [m for m in lock["supported"] if m not in models]
    files = {"three-claims": forest(order), "by-parent": parent_map(order)}
    files.update(examples(order))
    write_json(REPORT / "figures.json", {k + ".png": v for k, v in files.items()})


if __name__ == "__main__":
    main()
