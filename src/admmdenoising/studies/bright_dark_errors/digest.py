"""Generate tables and one comparison chart directly from the checked E08 CSV exports."""

from PIL import Image, ImageDraw

from .archive import REPORT, read_rows
from .figures import INK, MUTED, RUST, TEAL, text

MODELS = {
    "frozen": "Frozen FFDNet",
    "1k-uniform": "Uniform 1k",
    "1k-spatial": "Spatial 1k",
    "drunet": "DRUNet",
    "bm3d": "BM3D",
    "oidn": "Guided OIDN",
    "oidn-rgb": "RGB OIDN",
    "optix": "Guided OptiX",
}
NAMES = {"single": "Direct", "scalar": "Scalar", "firefly": "Firefly", "pooled": "Pooled"}


def name(arm):
    """Shorten archive arm names for the comparison tables."""
    if arm == "raw":
        return "Raw"
    m, s = arm.split("/")
    return MODELS[m] + " · " + NAMES[s]


def score(r, k, n=5):
    """Format a numeric field at the requested display precision."""
    return f"{float(r[k]):.{n}f}"


def effect(r):
    """Show the signed paired difference and its interval together."""
    return f"{float(r['delta']):+.5f} [{float(r['lo_delta']):+.5f}, {float(r['hi_delta']):+.5f}]"


def change(r):
    """Format relative improvement with an explicit sign."""
    return f"{float(r['gain_pct']):+.2f}%"


def chart(data):
    """Plot quality changes alongside artifact tradeoffs for matched comparisons."""
    width, rowh, top = 1610, 48, 215
    img = Image.new("RGB", (width, top + 16 * rowh + 135), "white")
    d = ImageDraw.Draw(img)
    text(d, (40, 28), "How changing the ADMM weights affects reconstruction", 36, True)
    text(
        d,
        (40, 87),
        "E08   /   20 audit scenes, 120 observations   •   Each map vs its own eight-call scalar loop   •   Mean reference",
        22,
        False,
        MUTED,
    )
    cols = [
        "q",
        "rgb_rmse",
        "dim_rmse",
        "highlight_mae",
        "persistent_pos",
        "new_pos",
        "output_pos",
        "output_neg",
        "lost_highlights",
    ]
    heads = [
        "Relative q",
        "RGB",
        "Dim",
        "Highlight¹",
        "Persistent +",
        "New +",
        "All +",
        "All −",
        "Lost highlights²",
    ]
    xs = [415, 543, 671, 799, 956, 1097, 1222, 1347, 1490]
    for a, b, title in [
        (348, 862, "Error reduction, %   /   positive is better"),
        (885, 1567, "Change in pixel counts   /   negative is better"),
    ]:
        d.rectangle((a, 127, b, 163), fill="#e9f0f4")
        text(d, ((a + b) // 2, 133), title, 19, True, INK, "mt")
    text(d, (40, 179), "Denoiser", 19, True)
    text(d, (236, 179), "Map", 19, True)
    for x, title in zip(xs, heads):
        text(d, (x, 179), title, 18, True, INK, "mt")
    for i, (m, label) in enumerate(MODELS.items()):
        y = top + i * rowh * 2
        if i % 2 == 0:
            d.rectangle((34, y, 1570, y + rowh * 2 - 1), fill="#f4f7f9")
        d.line((34, y, 1570, y), fill="#ced9e2")
        text(d, (40, y + 33), label, 21, True)
        for j, w in enumerate(("firefly", "pooled")):
            yy = y + j * rowh
            text(d, (236, yy + 12), NAMES[w], 20, False, MUTED)
            for k, (x, metric) in enumerate(zip(xs, cols)):
                r = data[m + "/" + w, m + "/scalar", metric, 0]
                val = float(r["gain_pct"]) if k < 4 else round(float(r["delta"]) * 120)
                better = val > 0 if k < 4 else val < 0
                color = (TEAL if better else RUST) if val else MUTED
                label = f"{val:+.2f}" if k < 4 else f"{val:+,}"
                text(d, (x, yy + 12), label.replace("-", "−"), 21, True, color, "mt")
    yy = top + 16 * rowh + 19
    text(
        d,
        (40, yy),
        "¹ Mean absolute luminance error in the top 1%. All other error columns use RMSE.   ² Previously acceptable highlights now below tolerance.",
        20,
        False,
        MUTED,
    )
    text(
        d,
        (40, yy + 37),
        "Positive and negative refer to luminance errors beyond tolerance. Colors indicate direction only. See the paired intervals in effects.csv.",
        20,
        False,
        MUTED,
    )
    tmp = REPORT / "tradeoffs.pending"
    img.save(tmp, format="PNG")
    tmp.replace(REPORT / "tradeoffs.png")


def tables():
    """Summarize the checked score, penalty and reference-sensitivity exports."""
    data = {
        (r["candidate"], r["baseline"], r["metric"], int(r["spp"])): r
        for r in read_rows(REPORT / "effects.csv")
        if r["reference"] == "mean"
    }
    rows = {
        r["arm"]: r
        for r in read_rows(REPORT / "summary.csv")
        if r["reference"] == "mean" and r["spp"] == "0"
    }
    arms = ["raw"] + [m + "/" + w for m in MODELS for w in NAMES]
    chart(data)
    lines = [
        "# E08 audit tables",
        "",
        "All comparisons use the same 120 observations on 20 parents, with equal scene weights and the A/B mean image. "
        "The [results](RESULTS.md) interpret the changes. The [metric definitions](REPRODUCE.md) specify units and eligibility. "
        "See [per-spp means](summary.csv), [families and parents](by-group.csv.gz) and [all paired intervals](effects.csv) for the other views.",
        "",
        "## K8 weights vs matched scalar",
        "",
        "Positive gains favor the named weight. The Δq interval uses 10,000 paired parent resamples. "
        "W/T/L counts parents. The two spp columns give the separate gains in q.",
        "",
        "| Model and map | Δq [95%] | W/T/L | q gain | 8 spp | 32 spp | RGB gain | Dim gain | Highlight MAE gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        for w in ("firefly", "pooled"):
            a, b = m + "/" + w, m + "/scalar"
            q = data[a, b, "q", 0]
            vals = [
                change(data[a, b, k, s])
                for k, s in (
                    ("q", 0),
                    ("q", 8),
                    ("q", 32),
                    ("rgb_rmse", 0),
                    ("dim_rmse", 0),
                    ("highlight_mae", 0),
                )
            ]
            lines.append(
                f"| {name(a)} | {effect(q)} | {q['wins']}/{q['ties']}/{q['losses']} | "
                + " | ".join(vals)
                + " |"
            )
    lines.extend(
        [
            "",
            "## Linear and display quality",
            "",
            "Bias is signed output minus target luminance. All display metrics are means of unquantized image scores at unit exposure.",
            "",
            "| Method | q | RGB RMSE | Dim RMSE | Dim bias | Highlight RMSE | Highlight bias | Highlight MAE | PSNR dB | SSIM |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        r = rows[arm]
        vals = [
            score(r, k, 6)
            for k in (
                "q",
                "rgb_rmse",
                "dim_rmse",
                "dim_bias",
                "highlight_rmse",
                "highlight_bias",
                "highlight_mae",
            )
        ]
        lines.append(
            "| "
            + " | ".join([name(arm), *vals, score(r, "psnr_db", 3), score(r, "ssim", 6)])
            + " |"
        )
    lines.extend(
        [
            "",
            "## Outlier events",
            "",
            "Totals are pixel observations across the 120 frames. P, C, N and O mean persistent, corrected to tolerance, "
            "new and overcorrected to the opposite sign. Excess is the mean sum of linear luminance beyond threshold per image. "
            "New includes opposite-sign overshoots. See [all nine cells and rates](transitions.csv).",
            "",
            "| Method | P+ | C+ | N+ | O+ | Excess + | P− | C− | N− | O− | Excess − | Lost highlights |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        r = rows[arm]
        fields = [name(arm)]
        for sign in ("pos", "neg"):
            fields += [
                f"{int(r['total_' + k + '_' + sign]):,}"
                for k in ("persistent", "corrected", "new", "overcorrected")
            ]
            fields.append(score(r, "excess_" + sign, 3))
        lines.append("| " + " | ".join([*fields, r["total_lost_highlights"]]) + " |")
    lines.extend(
        [
            "",
            "## Map agreement with raw RGB error",
            "",
            "Each value averages six within-image Spearman correlations per parent. Positive Δ favors pooled.",
            "",
            "| Parent | Firefly | Pooled | Δ |",
            "|---|---:|---:|---:|",
        ]
    )
    # The stored sample count "0" denotes the combined 8 and 32 spp summary.
    for r in read_rows(REPORT / "map-summary.csv"):
        if r["scope"] in ("all", "parent") and r["spp"] == "0" and r["reference"] == "mean":
            lines.append(
                "| "
                + " | ".join([r["group"], *(score(r, k) for k in ("firefly", "pooled", "delta"))])
                + " |"
            )
    lines.extend(
        [
            "",
            "## Reference reversals",
            "",
            "These K8 weight-minus-scalar effects change sign across the three references after the 1e−7 tie rule. "
            "Counts are changes per image. [All contrasts and both spp](reference-sensitivity.csv) include strict sign changes as well.",
            "",
            "| Candidate | Metric | Mean target | A | B |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in read_rows(REPORT / "reference-sensitivity.csv"):
        if r["spp"] == "0" and r["reversal"] == "True" and r["baseline"].endswith("/scalar"):
            lines.append(
                "| "
                + " | ".join(
                    [
                        name(r["candidate"]),
                        r["metric"],
                        *(score(r, k, 8) for k in ("mean", "A", "B")),
                    ]
                )
                + " |"
            )
    tmp = REPORT / "tables.pending"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    tmp.replace(REPORT / "TABLES.md")


if __name__ == "__main__":
    tables()
