"""Readable slices of the verified tables. Full precision stays in the CSV files."""

import sys
from collections import defaultdict
from itertools import product

from .data import check, read_json, read_rows, sha256, verify
from .sweep_design import OUT, SEEDS
from .sweep_grid import GROUPS, code

TITLE = {
    "RU": "Raw-only · uniform",
    "RS": "Raw-only · spatial",
    "MU": "Mixed · uniform",
    "MS": "Mixed · spatial",
}
MAIN = ["S-O", "F-S", "P-S", "F-O", "P-O", "F-P"]


def f(x, n=2):
    """Format a fixed-precision value with a typographic minus."""
    return format(float(x), f".{n}f").replace("-", "−")


def signed(x, n=2):
    """Preserve an explicit sign on small changes."""
    return format(float(x), f"+.{n}f").replace("-", "−")


def interval(r, key="q_gain", n=2):
    """Combine the estimate and interval bounds at matching precision."""
    return signed(r[key], n) + " [" + ", ".join(signed(r[key + t], n) for t in ("_lo", "_hi")) + "]"


def wtl(r, prefix):
    """Format wins, ties and losses for the named comparison."""
    return "/".join(r[prefix + k] for k in ("wins", "ties", "losses"))


def put(path, text):
    """Write normalized UTF-8 text with a final newline."""
    data = (text.strip() + "\n").encode()
    if path.exists():
        check(path.read_bytes() == data, path)
    else:
        tmp = path.with_suffix(".pending")
        tmp.write_bytes(data)
        tmp.replace(path)


class Markdown:
    """Accumulate readable report sections from verified table rows."""

    def __init__(self, title):
        """Start the report with its top-level heading."""
        self.lines = ["# " + title]

    def paragraph(self, text):
        """Separate the next passage from preceding Markdown blocks."""
        self.lines.extend(["", text])

    def table(self, header, rows):
        """Render column labels, separator and data rows."""
        self.lines.append("")
        for row in [header, ["---"] + ["---:"] * (len(header) - 1), *rows]:
            check(len(row) == len(header), row)
            self.lines.append("| " + " | ".join(map(str, row)) + " |")

    def save(self, path):
        """Publish all sections in the order they were assembled."""
        put(path, "\n".join(self.lines))


class Evidence:
    """Resolve report values against verified main and optional placement exports."""

    def __init__(self, dest, placement=False):
        """Check the table digests and index method means and effects."""
        self.dest = dest
        self.source = dest / "analysis"
        self.placement = placement
        self.files = [self.source] + ([dest / "placement"] if placement else [])
        for d in self.files:
            for k, h in read_json(d / "summary.json")["files"].items():
                verify(d / k, h)
            verify(d / "summary.json", read_json(d / "replay.json")["inputs"])
        self.centers = read_json(self.source / "summary.json")["centers"]
        self.selected = {
            (r["group"], r["solver"]): r for r in read_rows(self.source / "selection.csv")
        }
        self.means = {
            r["method"]: r
            for r in self.rows("method-means.csv.gz")
            if r["reference"] == "mean" and r["training_seed"] == "mean" and r["spp"] == "both"
        }
        self.effects = {r["contrast"]: r for r in self.rows("effects.csv")}
        self.seeds = {
            r["contrast"]: r
            for r in self.rows("seed-consistency.csv.gz")
            if r["reference"] == "mean" and r["spp"] == "both" and r["metric"] == "q_gain"
        }
        self.spp = {
            (r["contrast"], r["spp"]): r
            for r in self.rows("effects-by-spp-reference.csv.gz")
            if r["reference"] == "mean"
        }
        self.ranges = {
            (r["contrast"], r["mode"], r["omitted"]): r for r in self.rows("ranges.csv.gz")
        }
        self.joint = {
            r["contrast"]: r for r in self.rows("joint.csv") if r["comparison"] == "outcome"
        }
        self.families = defaultdict(dict)
        for r in self.rows("parents-families.csv.gz"):
            if r["level"] == "family" and r["spp"] == "both":
                self.families[r["contrast"]][r["name"]] = r
        self.art = defaultdict(dict)
        for r in self.rows("artifact-effects.csv.gz"):
            if r["reference"] == "mean" and r["spp"] == "both":
                self.art[r["contrast"]][r["metric"]] = r
        self.costs = defaultdict(list)
        for r in self.rows("tradeoffs.csv.gz"):
            if r["scope"] == "case":
                self.costs[r["contrast"]].append(r)

    def rows(self, f):
        """Stream a table across the included analysis directories."""
        for d in self.files:
            if (d / f).exists():
                yield from read_rows(d / f)

    def method(self, g, m, sel="S"):
        """Resolve a solver or direct call at the selected center."""
        if m == "O":
            return code(g, "O")
        return code(g, m, float(self.selected[g, sel]["rho"]))

    def solver_rows(self, keys):
        """Format paired effects for the requested solver comparisons."""
        for k in keys:
            r = self.effects[k]
            yield [
                k,
                interval(r),
                interval(r, "q_delta", 5),
                interval(r, "rgb_gain"),
                wtl(r, "q_delta_"),
                r["q_delta_worst_parent"],
                signed(r["q_delta_worst"], 5),
            ]

    def table(self):
        """Write reconstruction, solver and interaction results."""
        a = Markdown("E09 supplement · reconstruction and interactions")
        a.paragraph(
            "Each estimate includes all 60 dev-v2 observations and all three fits. O means one pass, "
            "S scalar, F firefly, P native pooled and H the mean score over five firefly permutations. "
            "F-S compares F with S. Positive q and RGB gains favor the candidate. Ordinary differences are "
            "candidate minus baseline. Interaction differences measure changes in benefit. Brackets give paired "
            "95% parent intervals conditional on the fitted models and settings. The ten overlapping held-out fits "
            "induce dependence. Their intervals describe variability across the realized parent results only."
        )
        a.paragraph(
            "[Main report](RESULTS.md) · [Robustness](ROBUSTNESS.md) · [Image quality](QUALITY.md) · "
            "[All comparisons](analysis/effects.csv) · [Fold inputs and scores](analysis/selection-folds.csv.gz)"
        )
        a.paragraph("## How often did selection move?")
        a.table(
            [
                "Group / solver",
                "Full ρ",
                "Boundary",
                *[f"Folds at {c}" for c in self.centers],
                "SD of ρ",
            ],
            (
                [
                    g + " / " + m,
                    r["rho"],
                    r["boundary"],
                    *[r["folds_" + str(c)] for c in self.centers],
                    f(r["fold_sd"], 3),
                ]
                for (g, m), r in self.selected.items()
            ),
        )
        headers = [
            "Comparison",
            "q gain % [95%]",
            "Δq [95%]",
            "RGB gain % [95%]",
            "Parent W/T/L",
            "Worst parent",
            "Max Δq",
        ]
        # Compare each choice made on all scenes with its counterpart fitted without the scored
        # scene. Both use the same error scale.
        gaps = list(read_rows(self.source / "full-vs-held.csv"))
        for g in GROUPS:
            a.paragraph(f"## {g} · {TITLE[g]}")
            a.paragraph(
                "The historical unit center is outside the search. No unit-center pooled predictions exist. "
                "Timing is the mean logical CPU duration per image, including the shared first call. "
                "Map construction uses the E05 component costs."
            )
            keys = (
                [code(g, "O")]
                + [code(g, m, c) for c in self.centers for m in "SFP"]
                + [code(g, m, 1) for m in "SF"]
            )
            a.table(
                ["Pipeline", "q", "RGB RMSE", "Gain vs O %", "Solver ms", "Maps ms", "Total ms"],
                (
                    [
                        k,
                        f(self.means[k]["q"], 6),
                        f(self.means[k]["rgb_rmse"], 7),
                        signed(
                            100 * (1 - float(self.means[k]["q"]) / float(self.means[keys[0]]["q"]))
                        ),
                        *[
                            f(1000 * float(self.means[k][v]), 2)
                            for v in ("solver_s", "map_s", "total_s")
                        ],
                    ]
                    for k in keys
                ),
            )
            a.paragraph("### Fixed centers")
            a.table(
                headers,
                self.solver_rows(
                    [f"fixed-{c}/{g}/{p}" for c in self.centers for p in MAIN]
                    + [f"historical/{g}/{p}" for p in ("S-O", "F-S", "F-O")]
                ),
            )
            a.paragraph("### Selected settings")
            a.table(
                headers,
                self.solver_rows(
                    [
                        f"{pol}/{g}/{p}"
                        for pol in ("matched", "optimized", "held-matched", "held-optimized")
                        for p in MAIN
                    ]
                ),
            )
            a.paragraph("### How the parent estimates move")
            a.table(
                [
                    "Method",
                    "Full gain %",
                    "Held gain %",
                    "Change pp",
                    "Held parent SD pp",
                    "Reversal",
                ],
                (
                    [
                        r["full"],
                        signed(r["q_gain_full"]),
                        signed(r["q_gain_held"]),
                        signed(r["q_gain_gap"]),
                        f(self.effects[r["contrast"]]["q_gain_parent_sd"]),
                        r["q_gain_reversed"],
                    ]
                    for r in gaps
                    if "/" + g + "/" in r["full"]
                ),
            )
        if self.placement:
            a.paragraph("## Placement · mixed spatial")
            a.table(headers, self.solver_rows(["shuffle/MS/" + p for p in ("F-S", "H-S", "F-H")]))
        a.paragraph("## Comparing fitted models")
        a.paragraph(
            "The first group is the candidate. Spatial vs uniform changes both fitted weights and "
            "conditioning. Fixed comparisons use identical centers. Optimized rows may use different centers."
        )
        for label, groups in [
            ("Mixed vs raw-only", ["MU-RU", "MS-RS"]),
            ("Spatial vs uniform", ["RS-RU", "MS-MU"]),
        ]:
            a.paragraph("### " + label)
            a.table(
                headers,
                self.solver_rows(
                    [
                        k
                        for k, v in self.effects.items()
                        if v["group"] in groups and not v["kind"].endswith("interaction")
                    ]
                ),
            )
        a.paragraph("## Interactions")
        a.paragraph(
            "The first group’s gain minus the second’s is in percentage points. The last two columns "
            "subtract paired absolute improvements, in original units. Positive values indicate greater incremental "
            "benefit in the first group. Independently optimized interactions are pipeline effects. "
            "See [all three seeds](analysis/seed-effects.csv.gz)."
        )
        for pair in ("MU-RU", "MS-RS", "RS-RU", "MS-MU"):
            a.paragraph("### " + pair)
            vals = []
            for k, v in self.effects.items():
                if v["group"] != pair or not v["kind"].endswith("interaction"):
                    continue
                gains = [
                    100 * (1 - float(v["candidate" + t + "_q"]) / float(v["base" + t + "_q"]))
                    for t in ("", "2")
                ]
                vals.append(
                    [
                        v["policy"] + " · " + v["effect"],
                        signed(gains[1]),
                        signed(gains[0]),
                        interval(v),
                        interval(v, "q_delta", 5),
                        interval(v, "rgb_delta", 7),
                    ]
                )
            a.table(
                [
                    "Policy",
                    "First gain %",
                    "Second gain %",
                    "Interaction pp [95%]",
                    "Extra q [95%]",
                    "Extra RGB RMSE [95%]",
                ],
                vals,
            )
        a.save(self.dest / "TABLES.md")

    def quality(self):
        """Write regional error, display quality and artifact comparisons."""
        a = Markdown("E09 supplement · regional and display quality")
        a.paragraph(
            "[Findings](RESULTS.md) · [Reconstruction](TABLES.md) · [All differences, percentages and "
            "intervals](analysis/artifact-effects.csv.gz) · [Every tradeoff flag](analysis/tradeoffs.csv.gz) · "
            "[A and B sensitivity](analysis/reference-sensitivity.csv.gz)"
        )
        a.paragraph(
            "O means direct, S scalar, F firefly, P pooled and H shuffled. All values use the A/B mean "
            "target and 60 observations. Counts and excess sum after averaging seeds. The support consists of "
            "3,932,160 pixels, 14,125 raw positives, 2,600 raw negatives, 3,918,035 and 3,929,560 eligible for "
            "new positive and negative errors and 39,019 initially acceptable highlights. Rates use these "
            "summed denominators. The per-case ledgers retain all nine transition cells and every denominator. "
            "Signed bias and excess are in linear luminance units."
        )
        for g in GROUPS:
            a.paragraph(f"## {g} · {TITLE[g]}")
            keys = [k for k in self.means if k.startswith(g + "/")]
            a.table(
                [
                    "Method",
                    "q",
                    "RGB",
                    "Luma RMSE",
                    "Bias",
                    "Dim",
                    "Dim bias",
                    "High RMSE",
                    "High MAE",
                    "PSNR",
                    "SSIM",
                ],
                (
                    [
                        k,
                        *[
                            f(self.means[k][m], n)
                            for m, n in zip(
                                (
                                    "q",
                                    "rgb_rmse",
                                    "luminance_rmse",
                                    "luminance_bias",
                                    "dim_rmse",
                                    "dim_bias",
                                    "highlight_rmse",
                                    "highlight_mae",
                                    "psnr_db",
                                    "ssim",
                                ),
                                (5, 6, 6, 6, 6, 6, 6, 6, 2, 5),
                                strict=True,
                            )
                        ],
                    ]
                    for k in keys
                ),
            )
            a.table(
                [
                    "Method",
                    "Persistent +",
                    "New +",
                    "Excess +",
                    "Persistent −",
                    "New −",
                    "Excess −",
                    "Lost",
                    "Lost %",
                ],
                (
                    [
                        k,
                        *[
                            f(self.means[k][m], 2)
                            for m in (
                                "persistent_pos",
                                "new_pos",
                                "excess_pos",
                                "persistent_neg",
                                "new_neg",
                                "excess_neg",
                                "lost_highlights",
                            )
                        ],
                        f(100 * float(self.means[k]["lost_highlights_rate"]), 4),
                    ]
                    for k in keys
                ),
            )
            contrasts = [
                k
                for k, r in self.effects.items()
                if r["group"] == g
                and r["policy"] in ("matched", "optimized", "historical", "shuffle")
                and r["kind"] != "unit-sensitivity"
            ]
            a.paragraph("### Percentage changes relative to the baseline")
            a.paragraph(
                "Negative indicates a reduction. A higher PSNR or SSIM is better. The last two columns give "
                "absolute differences. A dash indicates a zero baseline."
            )
            a.table(
                [
                    "Contrast",
                    "q",
                    "RGB",
                    "Dim",
                    "High MAE",
                    "Persist +",
                    "New +",
                    "Lost",
                    "ΔPSNR",
                    "ΔSSIM",
                ],
                (
                    [
                        k,
                        *[
                            signed(self.art[k][m]["change_pct"])
                            if self.art[k][m]["change_pct"]
                            else "—"
                            for m in (
                                "q",
                                "rgb_rmse",
                                "dim_rmse",
                                "highlight_mae",
                                "persistent_pos",
                                "new_pos",
                                "lost_highlights",
                            )
                        ],
                        signed(self.art[k]["psnr_db"]["delta"], 3),
                        signed(self.art[k]["ssim"]["delta"], 6),
                    ]
                    for k in contrasts
                ),
            )
            a.paragraph("### Observations showing each tradeoff")
            a.paragraph(
                "Counts out of 60 use seed-mean scores per observation. Suppression means a decrease in "
                "persistent or total positive outliers. A display conflict means that PSNR or SSIM "
                "favors the opposite method. Columns can overlap."
            )
            cols = [
                "q_better_rgb_worse",
                "q_better_dim_worse",
                "rgb_better_dim_worse",
                "persistent_down_new_up",
                "suppressed_lost_more",
                "display_vs_q",
                "display_vs_rgb",
            ]
            a.table(
                [
                    "Contrast",
                    "q ↓ RGB ↑",
                    "q ↓ dim ↑",
                    "RGB ↓ dim ↑",
                    "Persist ↓ new ↑",
                    "Suppressed but lost ↑",
                    "Display vs q",
                    "Display vs RGB",
                ],
                (
                    [k, *[sum(r[v] == "True" for r in self.costs[k]) for v in cols]]
                    for k in contrasts
                ),
            )
            a.paragraph(
                " · ".join(
                    f"[{m} vs scalar](figures/crop-{g}-{m[0]}.png)" for m in ("Firefly", "Pooled")
                )
            )
        a.save(self.dest / "QUALITY.md")

    def robustness(self):
        """Summarize seed consistency and sensitivity to omitted scenes."""
        a = Markdown("E09 supplement · robustness")
        a.paragraph(
            "[Findings](RESULTS.md) · [Full seed statistics](analysis/seed-consistency.csv.gz) · "
            "[Omissions](analysis/omissions.csv.gz) · [Ranges and every reversal](analysis/ranges.csv.gz) · "
            "[Parents and families](analysis/parents-families.csv.gz) · [Joint outcomes](analysis/joint-parents.csv)"
        )
        a.paragraph(
            "Entries are gains in q, in percent. Interaction rows use percentage points. Seed means and "
            "sample SDs describe the three individual gains. The main gain uses a ratio after averaging the scores. "
            "The intervals describe variation over ten scenes. Fixed omissions retain original settings. Refit "
            "omissions reselect on the reduced set. In the held-out calculation these refits also exclude the "
            "scored parent. All omit-one results are diagnostic."
        )
        for g in GROUPS:
            a.paragraph(f"## {g} · {TITLE[g]}")
            pairs = [
                k
                for k, r in self.effects.items()
                if r["group"] == g
                and r["policy"] in ("matched", "optimized", "shuffle")
                and r["kind"] != "unit-sensitivity"
            ]
            self.seed_table(a, pairs)
            a.paragraph("### Excluding one seed or parent")
            self.omit_table(a, pairs)
            a.paragraph("### Family means")
            fam = sorted(self.families[pairs[0]])
            a.table(
                ["Contrast", *fam],
                ([k, *[signed(self.families[k][n]["q_gain"]) for n in fam]] for k in pairs),
            )
            a.paragraph("### Joint parent outcomes")
            a.paragraph(
                "Each parent contributes once. A tie with either baseline takes precedence. The optimized rows "
                "compare independently chosen centers. The linked CSV also includes same-center scalar outcomes."
            )
            a.table(
                ["Contrast", "Both", "Only scalar", "Only once", "Neither", "Any tie"],
                (
                    [k, *[r[n] for n in ("both", "scalar_only", "once_only", "neither", "tie")]]
                    for k, r in self.joint.items()
                    if "/" + g + "/" in k
                ),
            )
        a.paragraph("## Changing the training distribution or conditioning")
        for q in ("MU-RU", "MS-RS", "RS-RU", "MS-MU"):
            a.paragraph("### " + q)
            pairs = [
                k
                for k, r in self.effects.items()
                if r["group"] == q and not r["policy"].startswith("held")
            ]
            self.seed_table(a, pairs)
        a.save(self.dest / "ROBUSTNESS.md")

    def seed_table(self, a, pairs):
        """Show corresponding contrasts across training fits."""
        a.table(
            ["Comparison", *map(str, SEEDS), "Mean", "SD", "W/T/L", "8 spp", "32 spp"],
            (
                [
                    k,
                    *[signed(self.seeds[k]["seed_" + str(s)]) for s in SEEDS],
                    signed(self.seeds[k]["mean"]),
                    f(self.seeds[k]["sample_sd"]),
                    wtl(self.seeds[k], ""),
                    *[signed(self.spp[k, s]["q_gain"]) for s in ("8", "32")],
                ]
                for k in pairs
            ),
        )

    def omit_table(self, a, pairs):
        """Compare the effects of dropping a seed or a scene."""

        def line(k, mode):
            """Collect both omission ranges for one contrast and fitting policy."""
            out = [k, mode]
            for what in ("seed", "parent"):
                r = self.ranges[k, mode, what]
                out += [
                    signed(r["q_gain_min"]) + " to " + signed(r["q_gain_max"]),
                    r["q_gain_reversals"].replace("|", ", ") or "—",
                ]
            return out

        a.table(
            ["Comparison", "Mode", "Seed range", "Seed flips", "Parent range", "Parent flips"],
            (
                line(k, mode)
                for k in pairs
                for mode in ("fixed", "refit")
                if (k, mode, "seed") in self.ranges
            ),
        )


def main():
    """Build the reader tables, including placement only when verified."""
    data = Evidence(OUT, (OUT / "placement" / "replay.json").exists())
    data.table()
    data.robustness()
    data.quality()


if __name__ == "__main__":
    main()
