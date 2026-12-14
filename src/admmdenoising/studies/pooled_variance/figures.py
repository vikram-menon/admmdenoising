"""E05 method comparisons on development and exploratory audit only."""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from admmdenoising.core.weights import LUMA

from .data import REPORT, ROOT, read_inputs, read_json, sha256, write_json
from .metrics import save_csv
from .pilot import display, page, release_check


def figures(out):
    """Reproduce method comparisons and matched image examples from the score exports."""
    release_check()

    def read(file):
        """Read the primary mean-reference rows for a named result table."""
        with (out / (file + ".csv")).open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["reference"] == "mean":
                    yield r

    contrasts = ["pooled-scalar", "pooled-firefly", "pooled-shuffle", "pooled-flat", "pooled-oidn"]
    registry = read_json(out / "method-registry.json")
    aliases = registry["aliases"]
    observed = [
        r
        for r in read("paired")
        if r["contrast"].startswith("pool/fixed/") and r["contrast"].split("/")[-1] in contrasts
    ]
    plan = read_json(REPORT / "split-seeds.json")
    db = {v["id"]: v for v in read_json(ROOT / "dataset.json")["layouts"]}
    records = {p["id"]: p for p in plan["parents"] if p["split"] in ("dev-v2", "audit-v2")}
    paths = {(r["case"], r["method"]): (r["prediction_path"], r["array"]) for r in read("per-case")}
    panels = []
    points = []
    for split in sorted({r["split"] for r in observed}):
        assert split in ("dev-v2", "audit-v2")
        rows = [r for r in observed if r["split"] == split]
        families = sorted({r["family"] for r in rows})
        partial = len(families) < 8
        status = "Incomplete development pilot" if partial else split + "   /   exploratory"
        fig, axes = plt.subplots(1, 3, figsize=(12, 2.8 + 0.43 * len(families)), sharey=True)
        fig.subplots_adjust(
            top=0.68 if partial else 0.79, left=0.128, right=0.975, bottom=0.21, wspace=0.24
        )
        fig.text(
            0.035,
            0.93,
            "Where do pooled weights help?",
            fontsize=17,
            weight="bold",
            color="#143646",
            va="top",
        )
        fig.text(
            0.035,
            0.82 if partial else 0.87,
            status + "   /   matched differences relative to scalar, averaged within each parent",
            fontsize=10,
        )
        labels = ["K2, 8 spp", "K2, 32 spp", "K8, 8 spp", "K8, 32 spp"]
        colors = ["#087568", "#51b3a7", "#b1491b", "#ea9b4b"]
        for ax, field, title in zip(
            axes,
            ("delta_q", "delta_rgb_rmse", "delta_dim_rmse"),
            ("Relative RMSE", "RGB RMSE × 1,000", "Dim RMSE × 1,000"),
        ):
            ax.axvline(0, color="#98a7ae", lw=0.9)
            for i, lab in enumerate(labels):
                vs = []
                for f in families:
                    group = [
                        r
                        for r in rows
                        if r["family"] == f
                        and r["spp"] == ("8", "32")[i % 2]
                        and r["contrast"] == "pool/fixed/k" + ("2", "8")[i // 2] + "/pooled-scalar"
                    ]
                    assert len(group) % 3 == 0
                    vs.append(
                        np.mean([float(r[field]) for r in group])
                        * (1 if field == "delta_q" else 1000)
                    )
                ax.barh(
                    np.arange(len(families)) + 0.16 * (i - 1.5),
                    vs,
                    height=0.15,
                    color=colors[i],
                    label=lab,
                )
            ax.spines[:].set_visible(False)
            ax.set_yticks(np.arange(len(families)), labels=families)
            ax.locator_params(axis="x", nbins=4)
            ax.tick_params(length=0, labelsize=9)
            ax.set_title(title, fontsize=11, loc="left", weight="bold")
            ax.grid(axis="x", alpha=0.18)
        axes[0].invert_yaxis()
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower right",
            ncol=4,
            frameon=False,
            fontsize=9,
        )
        fig.text(0.035, 0.043, "Negative differences favor pooled.", fontsize=9)
        fig.savefig(out / f"{split}-paired.png", dpi=160, facecolor="white")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for a in axes:
            a.axhline(0, color="#879da1", linewidth=1)
            a.spines[["right", "top"]].set_visible(False)
        for i, lab in enumerate(labels):
            for p in sorted(set(r["parent"] for r in rows)):
                subset = [
                    r
                    for r in rows
                    if r["parent"] == p
                    and r["spp"] == ("8", "32")[i % 2]
                    and r["contrast"] == "pool/fixed/k" + ("2", "8")[i // 2] + "/pooled-scalar"
                ]
                # Collapse the three repeats to one plotted point per scene and sample budget.
                assert len(subset) == 3
                q = np.mean([float(r["delta_q"]) for r in subset])
                dom = np.mean([float(r["dominance"]) for r in subset])
                zero = np.mean([float(r["zero_n"]) / 65536 for r in subset])
                points.append(
                    dict(
                        split=split,
                        parent=p,
                        group=lab,
                        delta_q=q,
                        dominance=dom,
                        zero_fraction=zero,
                    )
                )
                for ax, x in zip(axes, [dom, 100 * zero]):
                    ax.scatter(
                        x,
                        q,
                        c=colors[i],
                        label=lab if p == min(r["parent"] for r in rows) else None,
                        s=30,
                        alpha=0.8,
                    )
        axes[0].set_ylabel("Pooled minus scalar, Δq")
        axes[0].set_xlabel("Mean floored maximum sample share")
        axes[1].set_xlabel("Zero samples (% of image)")
        axes[1].legend(frameon=False, fontsize=8, ncol=2)
        fig.suptitle(status + "   /   each point is one parent and sample count", fontsize=12)
        fig.savefig(out / f"{split}-support.png", dpi=150)
        plt.close(fig)
        cases = []
        for contrast, field, title in [
            ("k2/pooled-oidn", "delta_q", "Largest q gap to OIDN"),
            ("k8/pooled-scalar", "delta_dim_rmse", "Largest dim increase over scalar"),
            ("k2/pooled-firefly", "delta_q", "Largest q gap to firefly"),
        ]:
            row = min(
                (r for r in rows if r["contrast"] == "pool/fixed/" + contrast),
                key=lambda r: (-float(r[field]), r["case"]),
            )
            p = records[row["parent"]]
            bundle, t = read_inputs(p, int(row["spp"]), int(row["repeat"]), db[p["id"]])

            def array(key):
                """Load one archived prediction using the case and method lookup."""
                path, name = paths[row["case"], key]
                with np.load(path, allow_pickle=False) as z:
                    return z[name]

            pooled = array(row["candidate"])
            base = array(row["baseline"])
            target = t["mean"]
            local = np.abs((pooled - target) @ LUMA) - np.abs((base - target) @ LUMA)
            if "dim" in field:
                y = target @ LUMA
                local[y > np.quantile(y, 0.25)] = -np.inf
            y, x = np.unravel_index(np.argmax(local), local.shape)
            top, left = int(np.clip(y - 32, 0, 192)), int(np.clip(x - 32, 0, 192))
            sel = np.s_[top : top + 64, left : left + 64]
            tag = "pool/fixed/" + contrast.split("/")[0]
            names = [
                ("Raw", bundle["beauty"]),
                ("Spatial once", array(aliases["1k-spatial/direct"])),
                ("Scalar", array(aliases[tag + "/scalar"])),
                ("Firefly", array(aliases[tag + "/firefly"])),
                ("Pooled", pooled),
                ("OIDN once", array(aliases["oidn/direct"])),
                ("Reference", target),
            ]
            cases.append(
                (
                    title
                    + "   /   "
                    + row["case"]
                    + "   /   "
                    + contrast.split("/")[0].upper()
                    + f"   /   crop ({left}, {top})",
                    [(n, display(a[sel])) for n, a in names],
                )
            )
            panels.append(
                dict(
                    split=split,
                    case=row["case"],
                    criterion=title,
                    field=field,
                    effect=row[field],
                    contrast=contrast,
                    x0=left,
                    y0=top,
                    size=64,
                    peak_x=int(x),
                    peak_y=int(y),
                    exposure=1,
                    reference="mean",
                )
            )
        page(cases, 168).save(out / f"{split}-failures.png")
    save_csv(out / "support.csv", points)
    write_json(
        out / "figures.json",
        dict(
            crops=panels,
            code=sha256(__import__("pathlib").Path(__file__)),
            hashes={p.name: sha256(p) for p in out.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    figures(REPORT / sys.argv[1] if len(sys.argv) > 1 else REPORT)
