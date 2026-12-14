"""Readable slices of E05's complete tables. Use the recorded registry, never select on audit."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from .audit import read
from .data import REPORT, read_json, sha256, write_json
from .metrics import save_csv

OUT = REPORT / "comparisons"
MODES = ("fixed", "retuned")
SPLITS = ("dev-v2", "audit-v2")
VARIANTS = (
    "pooled-scalar",
    "pooled-firefly",
    "pooled-shuffle",
    "histogram-firefly",
    "pooled-histogram",
    "pooled-flat",
)
FAMILIES = {
    "diffuse": "Diffuse",
    "glossy": "Glossy",
    "glass": "Glass",
    "emitter": "Tiny emitter",
    "indirect": "Indirect",
    "outdoor": "Outdoor HDR",
    "texture": "Texture",
    "thin": "Thin geometry",
    "media": "Medium",
    "complex": "External mesh",
}


def compare_heatmap(rows):
    """Compare audit family effects at each fixed iteration and sampling budget."""
    blocks = [(m, k, s) for m in MODES for k in (2, 8) for s in (8, 32)]
    rows = {
        (v["unit"], v["contrast"], int(v["spp"])): v
        for v in rows
        if v["split"] == "audit-v2" and v["scope"] == "family" and v["reference"] == "mean"
    }
    fig, axs = plt.subplots(1, 2, figsize=(13.7, 6.4), sharey=True)
    fig.subplots_adjust(left=0.124, bottom=0.15, top=0.737, right=0.978, wspace=0.09)
    fig.text(
        0.033,
        0.947,
        "Does weighting help in every scene family?",
        fontsize=18,
        weight="bold",
        color="#122e46",
    )
    fig.text(
        0.033,
        0.893,
        "Exploratory audit   /   Spatial 1k with pooled weights compared with scalar ADMM at the same settings",
        fontsize=11,
        color="#334e68",
    )
    cmap = LinearSegmentedColormap.from_list("rwt", ["#913f22", "#f8f8f6", "#006a61"])
    for axis, (field, title) in zip(
        axs, (("gain_q", "Relative RGB RMSE"), ("gain_dim_rmse", "Dim luminance RMSE"))
    ):
        values = np.array(
            [
                [float(rows[f, f"pool/{m}/k{k}/pooled-scalar", s][field]) for m, k, s in blocks]
                for f in FAMILIES
            ]
        )
        assert np.isfinite(values).all()
        limit = max(1, np.quantile(abs(values), 0.95))
        axis.imshow(values, vmin=-limit, vmax=limit, cmap=cmap, aspect="auto")
        for (j, i), value in np.ndenumerate(values):
            axis.text(
                i,
                j,
                f"{value:+.1f}" if abs(value) >= 0.05 else "0.0",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(value) > 0.63 * limit else "#122e46",
            )
        for x in (1.5, 3.5, 5.5):
            axis.axvline(x, color="white", lw=4 if x == 3.5 else 2)
        for x, label in enumerate(("Fixed K2", "Fixed K8", "Tuned K2", "Tuned K8")):
            axis.text(
                (x + 0.5) / 4, 1.073, label, transform=axis.transAxes, ha="center", fontsize=10
            )
        axis.set_xticks(np.arange(8), ["8", "32"] * 4)
        axis.set_yticks(np.arange(10), list(FAMILIES.values()))
        axis.tick_params(
            length=0, labelsize=10, top=True, labeltop=True, labelbottom=False, bottom=False, pad=5
        )
        axis.spines[:].set_visible(False)
        axis.set_title(
            title + "   /   gain (%)",
            pad=39,
            weight="bold",
            fontsize=12,
            loc="left",
            color="#122e46",
        )
    fig.text(
        0.033,
        0.083,
        "Columns show 8 and 32 spp at each budget. Each cell averages two parents with three render repeats per parent.",
        fontsize=10,
    )
    fig.text(
        0.033,
        0.041,
        "Teal indicates lower error. Brown indicates higher error. Numbers are percent changes in error, with a separate color range per panel.",
        fontsize=9,
        color="#334e68",
    )
    fig.savefig(OUT / "audit-by-family.png", dpi=150)
    plt.close(fig)


def main():
    """Condense the verified registry and score tables into readable comparisons."""
    OUT.mkdir(exist_ok=True)
    registry = read_json(REPORT / "method-registry.json")
    # Use the registry frozen at selection time so the audit
    # summary cannot silently substitute another method.
    assert registry == read_json(REPORT / "selection.json")["registry"]
    aliases = registry["aliases"]
    means = {}
    for r in read(REPORT / "summary.csv"):
        if r["scope"] == "all" and r["spp"] == "0":
            means[r["split"], r["method"], r["reference"]] = r
    cases = []
    for label, key in sorted(aliases.items()):
        for split in SPLITS:
            m = means[split, key, "mean"]
            cases.append(
                dict(
                    split=split,
                    alias=label,
                    method=key,
                    **{
                        k: v
                        for k, v in m.items()
                        if k not in ("split", "method", "unit", "scope", "spp", "reference")
                    },
                    **{"q_" + ref: means[split, key, ref]["q"] for ref in ("A", "B")},
                )
            )
    save_csv(OUT / "methods.csv", cases)
    all_pairs = []
    pooling = []
    means = {}
    for r in read(REPORT / "gains.csv"):
        if r["qa"] != "all":
            continue
        if r["scope"] == "all" and r["spp"] == "0":
            means[r["split"], r["contrast"], r["reference"]] = r
        if r["contrast"].startswith("pool/") and r["contrast"].split("/")[-1] in VARIANTS:
            pooling.append(r)
    for split in SPLITS:
        for name, (a, b) in registry["pairs"].items():
            m = means[split, name, "mean"]
            c = {k: v for k, v in m.items() if k not in ("unit", "scope", "spp", "qa", "reference")}
            c.update(candidate=a, baseline="|".join(b) if isinstance(b, list) else b)
            for ref in ("A", "B"):
                other = means[split, name, ref]
                for k in ("delta_q", "delta_rgb_rmse", "gain_q", "gain_dim_rmse"):
                    c[k + "_" + ref] = other[k]
            c["sign_change"] = (
                min(float(c[k]) for k in ("delta_q", "delta_q_A", "delta_q_B"))
                < 0
                < max(float(c[k]) for k in ("delta_q", "delta_q_A", "delta_q_B"))
            )
            all_pairs.append(c)
    assert len(all_pairs) == 2 * len(registry["pairs"])
    save_csv(OUT / "effects.csv", all_pairs)
    save_csv(
        OUT / "pooling.csv",
        [v for v in pooling if v["scope"] == "all" and v["reference"] == "mean"],
    )
    compare_heatmap(pooling)
    support = defaultdict(list)
    for row in read(REPORT / "paired.csv"):
        label = row["contrast"]
        if (
            row["reference"] != "mean"
            or not label.startswith("pool/")
            or not label.endswith("/pooled-scalar")
        ):
            continue
        group = row["split"], row["family"], row["parent"], row["spp"], label
        support[group].append(row)
    points = []
    groups = defaultdict(list)
    for (split, family, parent, spp, label), rows in sorted(support.items()):
        assert len(rows) == 3

        def mean(k):
            """Average one reported field within the current group."""
            return float(np.mean([float(v[k]) for v in rows]))

        point = dict(
            split=split,
            family=family,
            parent=parent,
            spp=int(spp),
            comparison=label,
            dominance=mean("dominance"),
            zero_pct=100 * mean("zero_n") / 65536,
            delta_q=mean("delta_q"),
            delta_rgb=mean("delta_rgb_rmse"),
            delta_dim=mean("delta_dim_rmse"),
        )
        points.append(point)
        groups[split, spp, label].append(point)
    save_csv(OUT / "support.csv", points)
    assoc = []
    for (split, spp, label), rows in groups.items():

        def rank(field):
            """Measure rank association between a scene diagnostic and the paired error change."""
            x = [r[field] for r in rows]
            if len(set(x)) < 2:
                return None
            return float(spearmanr(x, [r["delta_q"] for r in rows]).statistic)

        assoc.append(
            dict(
                split=split,
                spp=int(spp),
                contrast=label,
                parents=len(rows),
                rho_dominance_delta_q=rank("dominance"),
                rho_zero_rate_delta_q=rank("zero_pct"),
                nonzero_support=sum(r["zero_pct"] > 0 for r in rows),
            )
        )
    save_csv(OUT / "associations.csv", assoc)
    hdr = [
        r
        for r in read(REPORT / "hdr-summary.csv")
        if r["scope"] == "parent"
        and r["spp"] == "0"
        and r["method"]
        in (
            aliases["raw"],
            aliases["1k-spatial/direct"],
            aliases["oidn/direct"],
            aliases["pool/fixed/k2/pooled"],
            aliases["pool/retuned/k8/pooled"],
        )
    ]
    save_csv(OUT / "hdr-parents.csv", hdr)
    write_json(
        OUT / "checksums.json",
        dict(
            code=sha256(Path(__file__)),
            files={p.name: sha256(p) for p in OUT.iterdir() if p.suffix in (".csv", ".png")},
        ),
    )
    print(
        len(cases),
        "method labels,",
        len(all_pairs),
        "paired effects,",
        len(points),
        "parent by spp comparisons",
    )


if __name__ == "__main__":
    main()
