"""Build the compact paper tables directly from the unrounded E13 ledgers."""

from admmdenoising.studies.intermediate_training.data import check, read_json, read_rows, sha256

from .design import DEV, GRID, OLD, OUT, SEEDS, TEST


def markdown(path, lines):
    """Write the reader tables and return their content digest."""
    data = ("\n".join(lines).strip() + "\n").encode("utf8")
    if path.exists():
        check(path.read_bytes() == data, path)
    else:
        with path.open("xb") as f:
            f.write(data)
    return sha256(path)


def primary(r):
    """Select combined budgets and mean fit scores against the averaged reference."""
    return r["spp"] == "both" and r["training_seed"] == "mean" and r["reference"] == "mean"


def estimate(row, k, places=2):
    """Display an estimate with its corresponding interval at one precision."""

    def show(s):
        """Format a signed field selected by its interval suffix."""
        return f"{float(row[k + s]):+.{places}f}"

    return f"{show('')} [{show('_lo')}, {show('_hi')}]"


def pair(row, title):
    """Render an ordered comparison or identify coincident solver settings."""
    if row["identical"] == "True":
        return f"| {title} | Same setting | — | 0 | All tied | — | 0 |"
    x = lambda m: float(row[m])
    return (
        f"| {title} | {x('q_candidate'):.6f} | {x('q_baseline'):.6f} | {estimate(row, 'q_gain')} | "
        f"{row['q_wins']}/{row['q_ties']}/{row['q_losses']} | "
        f"{x('e_candidate'):.7f} / {x('e_baseline'):.7f} | {estimate(row, 'e_gain')} |"
    )


def tables():
    """Combine the development, fold and transfer results into the paper tables."""
    lines = [
        "# E13 numerical tables",
        "",
        "These tables use the linear mean of the two references. Each parent receives equal weight. "
        "Positive gain means lower error. Intervals are the 2.5th and 97.5th percentiles of 10,000 paired parent draws. "
        "W/T/L counts parents with lower, tied or higher q within 10⁻⁷. Values are rounded only for display.",
        "",
        "O denotes one pass. S, F and P denote the scalar, firefly and pooled eight-call loops. "
        "P(S) uses the scalar-selected ρ and P(P) uses the independently selected pooled ρ. "
        "Repeated labels reuse the same observations. See the [development aliases](dev-v2/contrast-index.csv) "
        "and [test roles](test-v2/roles.csv).",
        "",
        "## Development grid",
        "",
        "Ten parents, 60 observations, 180 paired fits per comparison. The original centers are marked in bold. "
        "Every value uses both sample counts and the same three fits.",
        "",
    ]
    grid = {r["arm"]: r for r in read_rows(OUT / DEV / "grid.csv")}
    dev = {
        r["name"]: r for r in read_rows(OUT / DEV / "comparisons.csv") if r["reference"] == "mean"
    }
    lines += [
        f"One pass gave q = {float(grid['O']['q']):.6f} and e = {float(grid['O']['rgb_rmse']):.7f}.",
        "",
        "| ρ | S q | F q | P q | S e | F e | P e | P vs S gain in q (%) | W/T/L |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in GRID:
        cells = [f"**{r}**" if r in OLD else r]
        for field, n in (("q", 6), ("rgb_rmse", 7)):
            cells.extend(f"{float(grid[k + '@' + r][field]):.{n}f}" for k in "SFP")
        x = dev["fixed/" + r + "/P-S"]
        cells += [estimate(x, "q_gain"), "/".join(x["q_" + k] for k in ("wins", "ties", "losses"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "The [full grid comparisons](dev-v2/comparisons.csv) also give S−O, F−S, F−O, P−O and P−F at every center.",
        "",
        "## Development selection",
        "",
        "Each solver minimizes q over the same grid. The runner-up gap is the second setting’s q minus the chosen q. "
        "Fold frequencies count decisions after excluding every observation from one parent.",
        "",
        "| Grid | Solver | ρ | q | Runner-up ρ | Gap | Boundary | Exclusion choices (ρ × folds) |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    chosen = read_json(OUT / DEV / "selection.json")
    freq = list(read_rows(OUT / DEV / "choice-frequencies.csv"))
    for g in ("dense", "original"):
        for k in "SFP":
            v = chosen["grids"][g]["full"]["decisions"][k]
            counts = ", ".join(
                f"{r['rho']} × {r['fold_count']}"
                for r in freq
                if r["grid"] == g and r["solver"] == k and int(r["fold_count"])
            )
            boundary = "lower" if v["lower"] else "upper" if v["upper"] else "interior"
            lines.append(
                f"| {g} | {k} | {v['rho']} | {v['q']:.6f} | {v['runner_up']} | "
                f"{v['gap']:.8f} | {boundary} | {counts} |"
            )
    head = [
        "| Comparison | q candidate | q baseline | q gain (%) | W/T/L | e candidate / baseline | e gain (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for context, title in (
        ("dense/full", "Full development"),
        ("dense/folds", "Whole-parent exclusion"),
        ("original/full", "Original grid on development"),
        ("original/folds", "Original grid under exclusion"),
        ("tuning", "Dense winner versus the same solver’s original winner"),
    ):
        lines += ["", "### " + title, ""]
        if context.endswith("folds"):
            lines += [
                "Intervals condition on the ten realized fold choices. The nine-parent fitting sets overlap.",
                "",
            ]
        lines += head + [pair(v, v["label"]) for v in dev.values() if v["context"] == context]
    lines += (
        [
            "",
            "## Exploratory transfer",
            "",
            "The 20 E10 parents were held out from training and tuning. They were previously evaluated. "
            "Each distinct comparison uses 120 observations and 360 fit pairs. The same-setting row has zero change by identity. "
            "Only the frozen development settings are shown.",
            "",
        ]
        if any(r["identical"] == "True" for r in read_rows(OUT / TEST / "contrast-index.csv"))
        else [
            "",
            "## Exploratory transfer",
            "",
            "The 20 previously evaluated E10 parents were held out from training and tuning. "
            "Each comparison uses 120 observations and 360 fit pairs. Only the frozen settings are shown.",
            "",
        ]
    )
    lines += head + [
        pair(v, v["label"])
        for v in read_rows(OUT / TEST / "comparisons.csv")
        if v["reference"] == "mean"
    ]
    for split, title in ((DEV, "Development"), (TEST, "Exploratory test reuse")):
        # Several scientific labels may resolve to the same ordered pair of settings. Look up the
        # shared estimate through the contrast index.
        idx = {r["name"]: r["contrast"] for r in read_rows(OUT / split / "contrast-index.csv")}
        labels = ["P(S)-S(S)", "P(P)-S(S)"]
        if split == DEV:
            labels += ["dense/folds/" + k for k in labels]
        lines += [
            "",
            "## " + title + " by sample count and fit",
            "",
            "Each sensitivity column gives q gain in percent with the selected centers held fixed. "
            "Fit columns retain both sample counts. A and B use their own masks and raw denominators.",
            "",
            "| Comparison | Mean | 8 spp | 32 spp | 62026 | 62027 | 62028 | A | B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        effects = {
            (r["contrast"], r["reference"], r["spp"], r["training_seed"]): r
            for r in read_rows(OUT / split / "effects.csv")
        }
        for label in labels:
            key = idx[label]
            views = [("mean", spp, "mean") for spp in ("both", "8", "32")] + [
                ("mean", "both", str(s)) for s in SEEDS
            ]
            views += [(r, "both", "mean") for r in ("A", "B")]
            val = [f"{float(effects[key, *t]['q_gain']):+.2f}" for t in views]
            lines.append("| " + label + " | " + " | ".join(val) + " |")
        lines += [
            "",
            "### " + title + " regional changes",
            "",
            "Differences are candidate minus baseline. Counts sum over distinct images after averaging fits. "
            "Bias is signed. Positive count changes indicate more errors.",
            "",
            "| Metric | Comparison | Candidate | Baseline | Difference and 95% interval |",
            "|---|---|---:|---:|---:|",
        ]
        reg = {r["contrast"]: r for r in read_rows(OUT / split / "regional.csv") if primary(r)}
        displayed = set()
        for label in labels[:2]:
            key = idx[label]
            if key in displayed:
                continue
            displayed.add(key)
            for k in (
                "luminance_bias",
                "dim_bias",
                "dim_rmse",
                "highlight_mae",
                "highlight_rmse",
                "lost_highlights",
                "persistent_pos",
                "new_pos",
                "output_pos",
                "excess_pos",
                "persistent_neg",
                "new_neg",
                "output_neg",
                "excess_neg",
            ):
                v = reg[key]
                places = 7 if k.endswith(("rmse", "bias", "mae")) else 3
                lines.append(
                    f"| {k} | {label} | {float(v[k + '_candidate']):.{places}f} | "
                    f"{float(v[k + '_baseline']):.{places}f} | {estimate(v, k + '_delta', places)} |"
                )
        lines += [
            "",
            f"[All paired effects]({split}/effects.csv) · [Regional intervals]({split}/regional.csv) · "
            f"[Per-parent results]({split}/by-parent.csv.gz) · [Per-family results]({split}/by-family.csv.gz) · "
            f"[Denominators, rates and display metrics]({split}/summary.csv) · "
            f"[Reference sensitivity]({split}/reference-sensitivity.csv)",
        ]
    return markdown(OUT / "TABLES.md", lines)
