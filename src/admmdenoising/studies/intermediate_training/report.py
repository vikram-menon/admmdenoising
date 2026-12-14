"""Build the E09 reader tables from verified, full-precision CSVs."""

from .data import CFG, REPORT, check, read_rows
from .stats import GROUPS, MODES, SEEDS


def f(n, places=5, signed=False):
    """Format a report value with optional sign and fixed precision."""
    return format(float(n), ("+" if signed else "") + "." + str(places) + "f").replace("-", "−")


def diff(n, places=5):
    """Make both directions of a change explicit in the table."""
    return f(n, places, True)


def interval(r, key, lo, hi, places=5):
    """Show a signed estimate and its lower and upper limits."""
    return f"{diff(r[key], places)} [{diff(r[lo], places)}, {diff(r[hi], places)}]"


def name(m):
    """Translate an internal method ID into its report label."""
    return (
        m.replace("raw-only-", "Raw ")
        .replace("mixed-", "Mixed ")
        .replace("frozen", "Frozen")
        .replace("/single", " once")
        .replace("/scalar", " scalar")
        .replace("/firefly", " firefly")
    )


def mean_rows(file):
    """Filter a table to the primary paired-reference summary."""
    # Use the same reference and budget slice for all columns of the main comparison.
    return [r for r in read_rows(REPORT / file) if r["reference"] == "mean" and r["spp"] == "both"]


def main():
    """Generate the training comparison tables from the checked CSV exports."""
    methods = [m + "/" + t for m in GROUPS + ["frozen"] for t in MODES]
    summary = {
        r["method"]: r for r in mean_rows("summary.csv") if r["training_seed"] in ("mean", "frozen")
    }
    effects = {
        (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
        for r in read_rows(REPORT / "effects.csv")
    }
    primary = "raw-only-spatial/single vs raw-only-uniform/single"
    points = [
        r
        for r in effects.values()
        if r["training_seed"] in ("mean", "frozen")
        and r["reference"] == "mean"
        and r["spp"] == "both"
    ]
    check(len(points) == 39 and points[0]["contrast"] == primary, "First comparison")
    seeds = {(r["contrast"], r["effect"]): r for r in mean_rows("seed-consistency.csv")}
    interactions = mean_rows("training-interactions.csv")
    lines = [
        "# E09 development tables",
        "",
        "## Raw-only spatial vs uniform in one pass",
        "",
        "The target is the mean image of A and B. Each of ten development parents contributes three repeats at 8 and 32 samples per pixel (spp). q divides linear RGB RMSE by the raw error on the same observation. Lower q and RMSE are better. Δ is spatial minus uniform in the first table. Wins, ties and losses (W/T/L) count parents with a tolerance of 10⁻⁷.",
        "",
        "| Seed | Uniform q | Spatial q | Δq | Uniform RMSE | Spatial RMSE | ΔRMSE | W/T/L in q |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def wtl(r, k="q"):
        """Format wins, ties and losses for the requested metric."""
        return "/".join(r[k + "_" + x] for x in ("wins", "ties", "losses"))

    for s in [*map(str, SEEDS), "mean"]:
        r = effects[primary, "mean", "both", s]
        lines.append(
            f"| {s} | {f(r['q_baseline'])} | {f(r['q_candidate'])} | {diff(r['q_delta'])} | "
            f"{f(r['rgb_rmse_baseline'], 7)} | {f(r['rgb_rmse_candidate'], 7)} | "
            f"{diff(r['rgb_rmse_delta'], 7)} | {wtl(r)} |"
        )
    lines += [
        "",
        "[Parent × seed chart](raw-only-seeds.png) · [Data](raw-only-parents.csv) · [Full interpretation](RESULTS.md)",
        "",
        "## All 15 pipelines",
        "",
        "The four trained groups average scores from seeds 62026–62028 within each input. Each frozen comparison reuses the same E06 result. The scalar rows at ρ = 1 check the repeated-call identity for trained models. The competitive frozen K8 scalar and firefly settings use ρ = 0.75. All firefly rows use αW = 0.9.",
        "",
        "| Method | q | Linear RMSE | Dim RMSE | Dim bias | Highlight MAE | PSNR (dB) | SSIM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        r = summary[m]
        lines.append(
            f"| {name(m)} | "
            + " | ".join(
                f(r[k], n)
                for k, n in [
                    ("q", 5),
                    ("rgb_rmse", 7),
                    ("dim_rmse", 6),
                    ("dim_bias", 6),
                    ("highlight_mae", 6),
                    ("psnr_db", 3),
                    ("ssim", 5),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "[Means by reference, seed and spp](summary.csv) · [By parent](parent-summary.csv.gz) · [By family](by-family.csv.gz)",
        "",
        "## Outliers and highlight loss",
        "",
        "Each cell summarizes 60 inputs. Counts and excess are totals after averaging over seeds, so counts can be fractional. Persistent errors keep the original sign. New errors enter that sign from either other state. Excess sums luminance error beyond the signed threshold. The denominator for lost highlights includes only initially acceptable highlights.",
        "",
        "| Method | Persistent + | New + | Excess + | Persistent − | New − | Excess − | Highlights lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        r = summary[m]
        lines.append(
            f"| {name(m)} | "
            + " | ".join(
                f(r[k], 2 if "excess" in k else 1)
                for k in (
                    "persistent_pos",
                    "new_pos",
                    "excess_pos",
                    "persistent_neg",
                    "new_neg",
                    "excess_neg",
                    "lost_highlights",
                )
            )
            + " |"
        )
    first = summary[methods[0]]
    lines += [
        "",
        f"Positive denominators are {float(first['raw_pos']):,.0f} persistent and "
        f"{float(first['eligible_new_pos']):,.0f} eligible for new events. Negative denominators are "
        f"{float(first['raw_neg']):,.0f} and {float(first['eligible_new_neg']):,.0f}. "
        f"{float(first['eligible_highlights']):,.0f} highlights were eligible for loss.",
        "",
        "[Artifact differences and intervals](artifact-effects.csv) · [All transition cells](artifact-metrics.csv.gz) · [Frozen rows](frozen-artifact-metrics.csv.gz)",
        "",
        "## Training and ADMM",
        "",
        "G is the percent reduction in mean q from one pass to K8 firefly. The interaction is G for mixed training minus G for raw-only in percentage points (pp). Absolute benefit uses (once − firefly) on each input and then mixed minus raw-only. Positive values mean the loop gained more after mixed training. The mean G uses the ratio of seed-averaged scores. The mean of three seed-specific ratios is a different summary.",
        "",
        "| C | Seed | Raw q once → K8 | Mixed q once → K8 | Raw G (%) | Mixed G (%) | Difference (pp) | Extra q benefit | Extra RGB benefit |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in interactions:
        lines.append(
            f"| {r['conditioning']} | {r['training_seed']} | {f(r['q_raw_once'])} → {f(r['q_raw_firefly'])} | "
            f"{f(r['q_mixed_once'])} → {f(r['q_mixed_firefly'])} | {diff(r['G_raw_pct'], 2)} | "
            f"{diff(r['G_mixed_pct'], 2)} | {diff(r['G_mixed_minus_raw_pp'], 2)} | "
            f"{diff(r['q_extra_benefit'])} | {diff(r['rgb_rmse_extra_benefit'], 7)} |"
        )
    lines += [
        "",
        "| C | ΔG in pp [95%] | Extra q benefit [95%] | Extra RGB benefit [95%] |",
        "|---|---:|---:|---:|",
    ]
    for r in interactions:
        if r["training_seed"] == "mean":
            lines.append(
                f"| {r['conditioning']} | {interval(r, 'G_mixed_minus_raw_pp', 'pp_lo', 'pp_hi', 2)} | "
                f"{interval(r, 'q_extra_benefit', 'q_lo', 'q_hi')} | "
                f"{interval(r, 'rgb_rmse_extra_benefit', 'rgb_rmse_lo', 'rgb_rmse_hi', 7)} |"
            )
    lines += [
        "",
        "[All interactions](training-interactions.csv) · [Within-input differences](interaction-cases.csv.gz)",
        "",
        "## Paired contrasts",
        "",
        "Candidate minus baseline, with 95% paired parent intervals conditional on the observed training seeds. Positive gain means a lower error. Each resample recomputes both means and their ratio. W/T/L counts ten parent means. Frozen comparisons change the training, strength and, for both loops, the center and hardware. Interpret these as pipeline differences.",
        "",
        "| Candidate | Baseline | Δq [95%] | q gain (%) | W/T/L | ΔRGB RMSE [95%] | RGB gain (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in points:
        lines.append(
            f"| {name(r['candidate'])} | {name(r['baseline'])} | {interval(r, 'q_delta', 'q_lo', 'q_hi')} | "
            f"{diff(r['q_gain_pct'], 2)} | {wtl(r)} | {interval(r, 'rgb_rmse_delta', 'rgb_rmse_lo', 'rgb_rmse_hi', 7)} | "
            f"{diff(r['rgb_rmse_gain_pct'], 2)} |"
        )
    lines += [
        "",
        "[All effects](effects.csv) · [Frozen comparisons](frozen-comparisons.csv) · [Parent differences](parent-effects.csv.gz) · [Family differences](family-effects.csv.gz)",
        "",
        "## Seed consistency",
        "",
        "For Δq, lower favors the candidate. For interactions, positive favors a larger benefit under mixed training. I/T/W counts improved, tied, worse across three paired seeds. SD is the sample standard deviation across seeds. Each ratio here is computed per seed first.",
        "",
        "| Difference | 62026 | 62027 | 62028 | Mean | SD | I/T/W |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (key, k), r in seeds.items():
        if k not in (
            "delta_q",
            "G_mixed_minus_raw_pp",
            "q_extra_benefit",
            "rgb_rmse_extra_benefit",
        ):
            continue
        title = (
            name(key)
            if k == "delta_q"
            else key
            + " · "
            + {
                "G_mixed_minus_raw_pp": "pp",
                "q_extra_benefit": "q",
                "rgb_rmse_extra_benefit": "RGB",
            }[k]
        )
        decimals = 2 if k == "G_mixed_minus_raw_pp" else (7 if k == "rgb_rmse_extra_benefit" else 5)
        lines.append(
            "| "
            + title
            + " | "
            + " | ".join(
                diff(r[col], decimals) for col in ("seed_62026", "seed_62027", "seed_62028", "mean")
            )
            + " | "
            + f(r["sample_sd"], decimals)
            + f" | {r['improved']}/{r['tied']}/{r['worse']} |"
        )
    lines += [
        "",
        "[Seed results including absolute and artifact measures](seed-consistency.csv)",
        "",
        "## Sample counts and reference sensitivity",
        "",
        "Each 8 or 32 spp column uses 30 inputs on the same ten parents and the A/B mean target. The last three columns use both spp and a separately rebuilt denominator for each target. Near-zero entries are rounded only for display.",
        "",
        "| Candidate vs baseline | 8 spp Δq | 32 spp Δq | Mean target Δq | A Δq | B Δq |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in points:
        key = r["contrast"]
        lines.append(
            "| "
            + name(key)
            + " | "
            + " | ".join(
                diff(effects[key, ref, n, r["training_seed"]]["q_delta"])
                for ref, n in [
                    ("mean", "8"),
                    ("mean", "32"),
                    ("mean", "both"),
                    ("A", "both"),
                    ("B", "both"),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "[Sign checks by contrast, metric, seed and spp](reference-sensitivity.csv.gz) · [Scores](per-case.csv.gz) · [Paired cases](paired.csv.gz)",
        "",
    ]
    data = "\n".join(lines).encode("utf8")
    p = REPORT / "TABLES.md"
    if p.exists():
        check(p.read_bytes() == data, p)
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)


if __name__ == "__main__":
    main()
