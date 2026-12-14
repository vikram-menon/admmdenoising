"""Compact, deterministic views of E07 scores. No new evaluation or tuning."""

import csv
from collections import defaultdict
from pathlib import Path

from .figures import NAMES
from .plan import OUT, C


def read(folder, name):
    """Read the named measurement CSV from a report directory."""
    with (folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    """Parse a measured field before applying display precision."""
    return float(x)


def label(k):
    """Convert a pipeline key into a method label with its sample count."""
    alias, _, s = k.partition("@")
    if alias == "raw":
        title = "Raw"
    elif alias.startswith("matched/"):
        _, model, steps, kind = alias.split("/")
        title = f"{NAMES[model]} {steps.upper()} {kind}"
    else:
        model, kind = alias.split("/")
        title = f"{NAMES[model]} " + ("once" if kind == "single" else "first call")
    return f"{title} · {s}" if s else title


def table(lines, head, body):
    """Append a Markdown table after checking each row against the header."""
    cells = head.split("|")
    lines.extend(
        [
            "| " + " | ".join(cells) + " |",
            "|" + "|".join(["---"] + ["---:"] * (len(cells) - 1)) + "|",
        ]
    )
    for row in body:
        assert len(cells) == len(row)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def signed(x):
    """Preserve the direction of very small changes with significant digits."""
    return f"{num(x):+.5f}" if abs(num(x)) >= 0.000005 else f"{num(x):+.2g}"


def interval(r):
    """Show an error difference together with its paired interval."""
    return f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]"


def pct(r):
    """Display percentage gain with its direction."""
    return f"{num(r['gain_pct']):+.2f}%"


def wtl(r):
    """List scene wins, ties and losses in reporting order."""
    return "/".join(r[v] for v in ("wins", "ties", "losses"))


def make(folder=OUT):
    """Render the matched time, quality and budget comparisons from checked results."""

    def load(name):
        """Read a supporting table from the current run."""
        return read(folder, name)

    summary = {r["key"]: r for r in load("summary") if r["reference"] == "mean"}
    frontier = {
        r["key"]
        for r in load("frontier")
        if r["parent"] == "ALL" and r["reference"] == "mean" and r["on_frontier"] == "True"
    }
    equivalents = {
        (r["candidate"], r["pool"]): r
        for r in load("equivalent-spp")
        if r["parent"] == "ALL" and r["reference"] == "mean"
    }
    # Use only complete matched comparisons. A partial estimate would change which scenes
    # contribute to the reported effect.
    effects = {
        (r["contrast"], r["candidate"], r["baseline"], r["metric"], r["spp"], r["reference"]): r
        for r in load("effects")
        if r["complete"] == "True"
    }
    costs = [r for r in load("budget-summary") if r["reference"] == "mean"]
    keys = sorted(
        summary,
        key=lambda k: (
            list(NAMES).index(summary[k]["model"]),
            int(summary[k]["spp"]),
            int(summary[k]["step"]),
            summary[k]["solver"] != "scalar",
        ),
    )
    lines = [
        "# E07 · Measured comparisons",
        "",
        "[Findings](RESULTS.md) · [Parent results](quality.csv) · [Aggregate intervals](summary.csv) · "
        "[Contrasts](effects.csv) · [Time budgets](budget-summary.csv) · [Sample equivalents](equivalent-spp.csv)",
        "",
        "Every aggregate below covers ten parents. Every point uses three render seeds per parent and three "
        "timing repetitions per seed. Times are medians over repetitions, then seeds, averaged over parents. "
        "Errors are means over seeds and parents. The target is the float64 mean of A and B. "
        "Lower linear RGB RMSE, relative RMSE (q) and luminance RMSE are better.",
        "",
        "## Quality and cost at each measured setting",
        "",
        "The dim and highlight columns use reference luminance at or below the 25th and at or above the 99th "
        "percentile respectively. A dot marks the measured [aggregate frontier](frontier.csv). "
        "The parent median column helps show sensitivity to slow scenes.",
        "",
    ]
    table(
        lines,
        "Method|spp|Mean s|Parent median s|RGB RMSE|q|Dim|Highlight|Frontier",
        [
            [
                label(r["alias"]),
                r["spp"],
                f"{num(r['total_s']):.4f}",
                f"{num(r['median_parent_s']):.4f}",
                *[f"{num(r[m]):.6f}" for m in ("rgb_rmse", "q", "dim_rmse", "highlight_rmse")],
                "●" if k in frontier else "",
            ]
            for k in keys
            for r in [summary[k]]
        ],
    )
    lines.extend(
        [
            "## Changes on the same inputs",
            "",
            "Within each row the denoiser and input are fixed. The first call is the actual first output of that trajectory. "
            "Only the solver-weight comparison holds K fixed. Each row averages both sample counts equally before "
            "averaging parents. Δ is candidate minus control. Positive gains favor the candidate. W/T/L counts parents "
            "at tolerance 10⁻⁷. Brackets show the 95% paired parent bootstrap interval from 10,000 draws.",
            "",
        ]
    )
    for kind, title in (
        ("penalty", "Changing W at the same scalar center"),
        ("loop-vs-identical-first", "Iteration versus the first call"),
    ):
        lines.extend(["### " + title, ""])
        body = []
        for k in keys:
            m = summary[k]
            if m["spp"] != "8" or int(m["step"]) <= 1:
                continue
            c = m["alias"]
            b = f"matched/{m['model']}/k8/scalar" if kind == "penalty" else m["model"] + "/first"

            def find(metric, ref="mean"):
                """Find the combined-budget effect for the active method pair and target."""
                return effects[kind, c, b, metric, "both", ref]

            if (kind, c, b, "q", "both", "mean") not in effects:
                continue
            q = find("q")
            rgb = find("rgb_rmse")
            body.append(
                [label(c), interval(q), pct(q), wtl(q), interval(rgb), pct(rgb), q["worst_parent"]]
            )
        table(
            lines, "Candidate|Δq [95%]|q gain|W/T/L|ΔRGB RMSE [95%]|RGB gain|Worst Δq parent", body
        )
    lines.extend(
        [
            "### Reference sensitivity of the weight comparisons",
            "",
            "Signs use the same tie tolerance. [All reference checks](reference-sensitivity.csv) include "
            "absolute, dim and highlight changes, the standalone alternatives and both sample counts separately.",
            "",
        ]
    )
    body = []
    for (kind, c, b, m, s, ref), r in effects.items():
        if kind != "penalty" or m != "q" or s != "both" or ref != "mean":
            continue

        def get(metric, reference):
            """Retrieve the specified reference check for the current contrast."""
            return effects[kind, c, b, metric, "both", reference]

        body.append(
            [
                label(c),
                *[signed(get("q", t)["delta"]) for t in ("mean", "A", "B")],
                pct(get("dim_rmse", "mean")),
                pct(get("highlight_rmse", "mean")),
            ]
        )
    table(lines, "Candidate|Δq mean|Δq A|Δq B|Dim gain|Highlight gain", body)
    lines.extend(
        [
            "## Time budgets",
            "",
            "This is a descriptive comparison across the observed points. The lowest mean error within an aggregate "
            "budget can miss that same budget on individual parents. Both counts scenes where the candidate meets "
            "the anchor’s time and error. [All overruns](budgets.csv) are recorded in seconds. "
            "The [full comparison table](budget-summary.csv) includes paired intervals and gains.",
            "",
        ]
    )
    body = []
    for key in C["budgets"]:
        candidates = [r for r in costs if r["anchor"] == key]
        if not candidates:
            continue
        best = next(r for r in candidates if r["candidate"] == r["lowest_error_fit"])
        body.append(
            [
                label(key),
                f"{num(best['budget_s']):.4f}",
                f"{num(best['anchor_rgb_rmse']):.6f}",
                label(best["candidate"]),
                f"{num(best['candidate_s']):.4f}",
                f"{num(best['candidate_rgb_rmse']):.6f}",
                best["overruns"] + "/10",
                best["both_count"] + "/10",
            ]
        )
    table(
        lines,
        "Anchor · spp|s|RGB RMSE|Lowest mean error within mean budget · spp|s|RGB RMSE|Overruns|Both",
        body,
    )
    lines.extend(
        [
            "### Same-spp deployment comparisons",
            "",
            "All costs include rendering and copies. The identical-input controls above address the solver question. "
            "Frozen FFDNet, DRUNet and BM3D have a separate batched standalone path, so their end-to-end differences "
            "also include sampling. The [component table](component-comparisons.csv) reduces each measured component "
            "separately. Medians of components need not add to the median total.",
            "",
        ]
    )
    body = []
    for k in keys:
        r = summary[k]
        if int(r["step"]) <= 1:
            continue
        once = summary[r["model"] + "/single@" + r["spp"]]
        e = effects["loop-vs-standalone", r["alias"], once["alias"], "rgb_rmse", r["spp"], "mean"]
        t = effects["loop-vs-standalone", r["alias"], once["alias"], "total_s", r["spp"], "mean"]
        body.append(
            [label(k), e["paired_inputs"] + "/30", interval(e), pct(e), interval(t), wtl(t)]
        )
    table(
        lines,
        "Loop · spp|Identical inputs|ΔRGB RMSE [95%]|Gain|Δseconds [95%]|Faster/Tie/Slower",
        body,
    )
    lines.extend(
        [
            "## Measured sample equivalents",
            "",
            "A point qualifies when its mean RGB RMSE is at most the candidate’s. We search only the five raw or "
            "two single-call sample counts. The fastest qualifying method can differ from the one at the lowest "
            "sample count. The single-call pool includes the candidate when applicable. A dash means unreachable. "
            "The [full ledger](equivalent-spp.csv) also separates each single-call model, parent and reference. "
            "Its qualifier speed factor divides candidate time by the qualifying method’s time.",
            "",
        ]
    )
    body = []
    for k in keys:
        raw = equivalents[k, "raw"]
        once = equivalents[k, "any-single"]
        body.append(
            [
                label(k),
                raw["lowest_spp"] or "—",
                raw["fastest_spp"] or "—",
                f"{num(raw['fastest_s']):.4f}" if raw["fastest_s"] else "—",
                once["lowest_spp"] or "—",
                label(once["fastest_key"]) if once["fastest_key"] else "—",
                f"{num(once['fastest_s']):.4f}" if once["fastest_s"] else "—",
            ]
        )
    table(
        lines,
        "Candidate · spp|Lowest raw spp|Fastest raw spp|Raw s|Lowest single spp|Fastest single · spp|Single s",
        body,
    )
    path = folder / "TABLES.md"
    path.with_suffix(".pending").write_bytes(("\n".join(lines) + "\n").encode())
    path.with_suffix(".pending").replace(path)


if __name__ == "__main__":
    make()
