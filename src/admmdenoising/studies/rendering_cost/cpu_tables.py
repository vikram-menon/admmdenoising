"""Rebuild human-readable E07-CPU tables from the checked numeric records."""

import csv
import math
from collections import Counter

import numpy as np

from .cpu_figures import get_summary, label
from .cpu_plan import ART, ORIGINAL, OUT, PARENTS, C, read_json
from .cpu_verify import rows


def f(x, n=4):
    """Format a measurement at fixed precision or mark it unavailable."""
    if x in (None, ""):
        return "—"
    return f"{float(x):.{n}f}"


def s(x, n=2):
    """Show a signed difference while retaining missing values."""
    return f"{float(x):+.{n}f}" if x not in (None, "") else "—"


def effect(r, percent=False):
    """Display an available paired estimate and its interval in the requested units."""
    if not r:
        return "Unavailable"
    if percent:
        return f"{s(r['gain_pct'])}% [{s(r['gain_lo'])}, {s(r['gain_hi'])}]"
    n = 6 if r["metric"] == "rgb_rmse" else 5
    return f"{s(r['delta'], n)} [{s(r['lo'], n)}, {s(r['hi'], n)}]"


def table(header, body):
    """Assemble a Markdown table from the supplied headers and data rows."""
    return "\n".join(
        "| " + " | ".join(map(str, r)) + " |"
        for r in [header, ["---"] + ["---:"] * (len(header) - 1), *body]
    )


def main():
    """Render the measured frontier, matched-budget and sample-cost summaries."""
    report = [
        "# E07-CPU · Complete comparison tables",
        "[Interpretation](RESULTS.md) · [Reproduction](REPRODUCE.md) · [Machine-readable evidence](coverage.json)",
        "All settings below cover ten audit parents, three fresh CPU render seeds and three independent timings per seed. "
        "We score the first retained prediction for each seed against the float64 A/B mean image, then against A and B separately. "
        "Times in seconds include rendering unless labeled inference. Each seed contributes the median of its three timings. "
        "Each parent contributes the median of three seed times and the average of three seed errors. "
        "The intervals are exploratory paired parent percentile intervals using 10,000 resamples. "
        "Positive percentage gains and negative differences favor the candidate. The dot in a method label precedes its input spp.",
    ]
    out = report.append
    data = get_summary()
    coverage = read_json(OUT / "coverage.json")
    order = sorted(data, key=lambda k: (int(data[k]["spp"]), int(data[k]["step"]), k))
    out("## CPU performance")
    out(
        "Native scalar denotes a separately timed batched scalar control. Other scalar loops use independent one-sample draws matched to firefly. "
        "FFD denotes frozen FFDNet. Inference includes streaming statistics and preprocessing. Component medians are reduced independently. "
        "[Parent measurements](quality.csv) · [Summary and intervals](summary.csv) · [Counts](configuration-coverage.csv)"
    )
    # Use the overall mean-reference frontier here. A method may still be efficient on a particular
    # scene even if it is absent from this set.
    front = {
        r["key"]
        for r in rows("frontier")
        if r["reference"] == "mean" and r["parent"] == "ALL" and r["on_frontier"] == "True"
    }
    out(
        table(
            [
                "Method · spp",
                "Role",
                "Mean s",
                "Median s",
                "Inference s",
                "RGB RMSE",
                "Median RGB",
                "q",
                "Dim",
                "Highlight",
                "Frontier",
            ],
            [
                [
                    label(k),
                    data[k]["role"],
                    f(data[k]["total_s"]),
                    f(data[k]["total_s_median"]),
                    f(data[k]["inference_s"]) if data[k]["step"] != "0" else "—",
                    f(data[k]["rgb_rmse"], 6),
                    f(data[k]["rgb_rmse_median"], 6),
                    f(data[k]["q"]),
                    f(data[k]["dim_rmse"], 6),
                    f(data[k]["highlight_rmse"], 6),
                    "Yes" if k in front else "",
                ]
                for k in order
            ],
        )
    )
    if coverage["missing_ledger"]:
        out(
            "The [missing ledger](missing.csv) lists all unavailable cells. Incomplete settings are excluded from full-parent estimates."
        )
    out("## Penalty, iteration and deployment")
    out(
        "Changing W compares two stack loops on the same inputs. Iteration uses the first prediction of that actual loop. "
        "The deployment comparison uses a standalone render, so different draw paths may contribute. The K8 comparison holds solver and draw path fixed. "
        "W/T/L counts parent wins, ties and losses using the 10⁻⁷ tolerance. Worst parent refers to Δq. "
        "[All effects](effects.csv) · [Paired data](paired.csv) · [Scene effects](by-parent.csv) · [Reference checks](reference-sensitivity.csv)"
    )
    fx = {(v["reference"], v["contrast"], v["candidate"], v["metric"]): v for v in rows("effects")}
    for name, heading in (
        ("weight", "Firefly vs matched scalar"),
        ("iteration", "Loop vs its actual first call"),
        ("K8-vs-K2", "K8 vs K2"),
        ("vs-direct", "Loop vs native direct"),
        ("acquisition", "Stack scalar vs native scalar"),
        ("vs-batched-scalar", "Firefly vs native scalar"),
        ("guides", "Guided vs RGB-only OIDN"),
        ("vs-frozen", "OIDN vs FFDNet once"),
        ("loop-vs-oidn", "FFDNet loop vs guided OIDN once"),
        ("loop-vs-rgb", "FFDNet loop vs RGB-only OIDN once"),
    ):
        body = []
        for k in order:
            a = fx.get(("mean", name, k, "q"))
            if a is None:
                continue
            b = fx["mean", name, k, "rgb_rmse"]
            body.append(
                [
                    label(k),
                    effect(a, True),
                    effect(a),
                    effect(b, True),
                    effect(b),
                    "/".join(a[n] for n in ("wins", "ties", "losses")),
                    a["worst_parent"] + " " + s(a["worst_delta"], 4),
                ]
            )
        out("### " + heading)
        out(
            table(
                [
                    "Candidate · spp",
                    "q gain [95%]",
                    "Δq [95%]",
                    "RGB gain [95%]",
                    "ΔRGB RMSE [95%]",
                    "q W/T/L",
                    "Worst Δq",
                ],
                body,
            )
            if body
            else "Unavailable within the verified scope."
        )
    out("## Measured time budgets")
    out(
        "The lowest-error feasible pipeline can include the anchor. Joint hits require no time overrun and an RGB RMSE decrease greater than 10⁻⁷. "
        "The feasible winner can differ by parent. [Complete budget grid](budgets.csv) · [Paired budget estimates](budget-summary.csv) · [All winners](budget-winners.csv)"
    )
    winners = {(v["reference"], v["parent"], v["anchor"]): v for v in rows("budget-winners")}
    summary = {(v["reference"], v["anchor"], v["candidate"]): v for v in rows("budget-summary")}
    b = []
    for key in C["anchors"]:
        m = winners["mean", "ALL", key]
        if m["available"] != "True":
            b.append([label(key), "—", "Unavailable", *(["—"] * 9)])
            continue
        v = summary["mean", key, m["best"]]
        b.append(
            [
                label(key),
                f(m["budget_s"]),
                label(m["best"]),
                f(v["candidate_s"]),
                f(100 * float(v["utilization"]), 1) + "%",
                f(v["candidate_rgb_rmse"], 6),
                f(v["candidate_dim_rmse"], 6),
                f(v["candidate_highlight_rmse"], 6),
                s(v["rgb_rmse_gain_pct"]) + "%",
                v["overruns"],
                v["both_count"],
                v["lowest_error_fit_count"],
            ]
        )
    out(
        table(
            [
                "Anchor · spp",
                "Budget s",
                "Winner · spp",
                "Time s",
                "Use",
                "RGB RMSE",
                "Dim",
                "Highlight",
                "RGB gain",
                "Overruns",
                "Joint hits",
                "Scene wins",
            ],
            b,
        )
    )
    out("### Paired differences for the aggregate choices")
    out(
        "The reported percentage gain compares the winner to the anchor. Joint misses include both time overruns and cases with no strict error improvement. "
        "Intervals are descriptive for this measured grid. No adjustment is made for choosing the best feasible mean."
    )
    body = []
    for key in C["anchors"]:
        m = winners["mean", "ALL", key]
        if m["available"] != "True":
            continue
        r = summary["mean", key, m["best"]]
        cells = []
        for metric in ("rgb_rmse", "dim_rmse", "highlight_rmse"):
            a = [s(r[metric + "_" + field], 6) for field in ("delta", "lo", "hi")]
            cells.append(f"{a[0]} [{a[1]}, {a[2]}]")
        body.append([label(key), *cells, r["misses"] or "None"])
    out(
        table(
            ["Anchor · spp", "ΔRGB [95%]", "Δdim [95%]", "Δhighlight [95%]", "Joint misses"], body
        )
    )
    out("### Best qualifying setting under each parent’s own time")
    out(
        table(
            ["Parent", *[label(k) for k in C["anchors"]]],
            [
                [
                    p,
                    *[
                        label(v["best"]) if v["available"] == "True" else "Unavailable"
                        for v in [winners["mean", p, k] for k in C["anchors"]]
                    ],
                ]
                for p in PARENTS
            ],
        )
    )
    out("### Reference sensitivity of the aggregate budget choices")
    out(
        "See the [repetition and reference checks](budget-sensitivity.csv) for all parent-specific choices and "
        "[local direction changes](local-reference-changes.csv) for sensitivity of paired and budget contrasts."
    )
    out(
        table(
            ["Anchor", "Mean image", "A", "B"],
            [
                [
                    label(k),
                    *[
                        label(winners[t, "ALL", k]["best"])
                        if winners[t, "ALL", k]["available"] == "True"
                        else "Unavailable"
                        for t in ("mean", "A", "B")
                    ],
                ]
                for k in C["anchors"]
            ],
        )
    )
    out("## Measured equivalents")
    out(
        "Each row excludes itself. OIDN equivalents use standalone calls in either mode. "
        "The fastest column considers any other measured pipeline. A factor above one means that the competitor reached the row’s error in less time. "
        "A dash means no measured point reached the target. [By scene and reference](equivalent-spp.csv)"
    )
    eq = {
        (r["candidate"], r["pool"]): r
        for r in rows("equivalent-spp")
        if r["reference"] == "mean" and r["parent"] == "ALL"
    }
    body = []
    for k in order:
        if not int(data[k]["step"]):
            continue
        a, b, c = [eq[k, p] for p in ("raw", "oidn", "all-other")]
        body.append(
            [
                label(k),
                f(data[k]["rgb_rmse"], 6),
                a["lowest_spp"] or "—",
                label(b["lowest_key"]) if b["lowest_key"] else "—",
                label(c["fastest_key"]) if c["fastest_key"] else "—",
                f(c["fastest_s"]),
                f(c["qualifier_speedup_x"], 2) + "×" if c["fastest_key"] else "—",
            ]
        )
    out(
        table(
            [
                "Target · spp",
                "RMSE",
                "Raw spp",
                "Lowest OIDN · spp",
                "Fastest other · spp",
                "Seconds",
                "Factor",
            ],
            body,
        )
    )
    out("## Local sample-cost estimate")
    out(
        "Use raw 8→16 and 32→64 for the corresponding loop. Within each parent divide the additional time over the matching standalone "
        "by seconds per additional sample. The values below describe the unflagged scenes. A missing or nonpositive slope, a nonpositive seed increment, "
        "a small increment relative to timing variation or a loop timing reversal triggers a flag. These are local cost estimates. "
        "Only the preceding table measures error matches. [Every slope and flag](break-even.csv)"
    )
    out(
        table(
            [
                "Loop · spp",
                "Median extra s, all",
                "Stable n",
                "Median extra spp",
                "Mean extra spp",
                "Min",
                "Max",
                "Flagged n",
            ],
            [
                [
                    label(r["key"]),
                    f(r["median_extra_s"]),
                    r["stable"],
                    f(r["stable_median"], 2),
                    f(r["stable_mean"], 2),
                    f(r["stable_min"], 2),
                    f(r["stable_max"], 2),
                    r["flagged"],
                ]
                for r in rows("break-even-summary")
            ],
        )
    )
    out("## Acquisition pilot")
    pilot = read_json(OUT / "pilot.json")
    a = []
    for p in (*C["historical"], "complex-abeautifulgame"):
        v = pilot["historical"].get(p) or pilot["parents"][p]
        for spp, r in v["acquisition"].items():
            a.append(
                [
                    p,
                    spp,
                    *[
                        f(1000 * r[k], 2)
                        for k in (
                            "native_s",
                            "extract_s",
                            "stream_s",
                            "extra_extract_s",
                            "extra_stream_s",
                            "stats_s",
                            "map_and_w_s",
                        )
                    ],
                ]
            )
    out(
        "All values in ms, medians of three pilot repetitions. Extraction returns the individual draws. "
        "Streaming also forms a sample mean, the luminance statistics and W. Subtracting independent elapsed times includes rendering variation. "
        "The two rightmost columns measure those operations directly. [All pilot repetitions](acquisition.csv)"
    )
    out(
        table(
            [
                "Parent",
                "Spp",
                "Native",
                "Extract",
                "Stream + W",
                "Extract − native",
                "Stream − extract",
                "Stats",
                "Map + W",
            ],
            a,
        )
    )
    out("## Original E07 and CPU")
    out(
        "Each row compares complete pipelines with the same method label and sample count. The original T4 host used CPU OIDN on a two-vCPU Xeon. "
        "The CPU supplement uses eight threads on a Ryzen 9 6900HS. The draws differ. Times and errors are descriptive. "
        "[Separate host ledgers](cross-host.csv) · [Original E07](../../E07/e07-20261212-t4/RESULTS.md)"
    )
    old = get_summary(ORIGINAL)
    out(
        table(
            [
                "Method · spp",
                "CPU s",
                "CPU RMSE",
                "CPU q",
                "T4 host s",
                "T4 host RMSE",
                "T4 host q",
            ],
            [
                [
                    label(k),
                    f(data[k]["total_s"]),
                    f(data[k]["rgb_rmse"], 6),
                    f(data[k]["q"]),
                    f(old[k]["total_s"]),
                    f(old[k]["rgb_rmse"], 6),
                    f(old[k]["q"]),
                ]
                for k in order
                if k in old
            ],
        )
    )
    path = OUT / "TABLES.md"
    tmp = path.with_suffix(".pending")
    tmp.write_text("\n\n".join(report) + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)
    print("Comparison tables", path.stat().st_size)


if __name__ == "__main__":
    main()
