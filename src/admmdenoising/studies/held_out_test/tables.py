"""The same citation-ready tables for the dry run and the locked observations."""

import sys

from .data import REFS, REP, SEEDS, TEST, Reader, read, rows
from .stats import ENDPOINTS, FD, OD, OPT, RU, SD, F, M, O, R, S, U
from .timing import KEYS

NAMES = {
    FD: "Frozen once",
    OD: "Guided OIDN once",
    SD: "Spatial 1k once",
    OPT: "Guided OptiX once",
    F + "scalar": "Frozen scalar",
    F + "firefly": "Frozen firefly",
    O + "scalar": "OIDN scalar",
    O + "firefly": "OIDN firefly",
    S + "scalar": "Spatial 1k scalar",
    S + "pooled": "Spatial 1k pooled",
    "e02/oidn/short/firefly": "OIDN firefly K3",
    "bm3d/single": "BM3D once",
    "drunet/single": "DRUNet once",
    "raw": "Raw",
}
for g in (M, U, R, RU):
    for mode, label in (("single", "once"), ("firefly", "firefly")):
        NAMES[g + "/" + mode] = g.replace("-", " ").capitalize() + " " + label
SHORT = dict(
    zip(KEYS, ["Raw 32", "Frozen once", "K8 scalar", "K8 firefly", "OIDN once", "OptiX once"])
)


def num(v, n=5):
    """Format a measurement without converting missing values to zero."""
    if v == "" or v is None:
        return "—"
    return f"{float(v):.{n}f}".replace("-", "−")


def delta(r, n=5):
    """Show the signed difference and its scene interval."""
    return f"{num(r['delta'], n)} [{num(r['lower'], n)}, {num(r['upper'], n)}]"


def gain(r):
    """Show percentage gain and its interval on the same scale."""
    return f"{num(r['gain_pct'], 2)} [{num(r['gain_lower'], 2)}, {num(r['gain_upper'], 2)}]"


def triple(r):
    """List wins, ties and losses in a consistent order."""
    return "/".join(r[k] for k in ("wins", "ties", "losses"))


def pair(r, n=5):
    """Place candidate and baseline means side by side."""
    return f"{num(r['candidate_mean'], n)} / {num(r['baseline_mean'], n)}"


def pstring(v):
    """Keep small p-values visible with significant-digit formatting."""
    return f"{float(v):.6g}" if v else "—"


def count(v):
    """Group thousands and retain fractional counts averaged over fits."""
    return f"{float(v):,.1f}".removesuffix(".0")


def markdown(file, lines):
    """Normalize the final newline before writing the Markdown table."""
    text = "\n".join(lines).strip() + "\n"
    if file.exists():
        assert file.read_text(encoding="utf8") == text, file
    else:
        tmp = file.with_suffix(".tmp")
        tmp.write_bytes(text.encode())
        tmp.replace(file)


def tables(out, title):
    """Build quality and regional tables from full-precision comparison rows."""
    # Index both metrics with the same fit, target and sample budget to avoid mixing different sets
    # of observations in one row.
    ix = {
        (r["contrast"], r["training_seed"], r["reference"], r["spp"], r["metric"]): r
        for r in rows(out / "effects.csv")
    }
    tests = {r["contrast"]: r for r in rows(out / "tests.csv")}
    winner = read(REP / "selection.json")["winner"]
    keys = read(out / "analysis.json")["contrasts"]

    def values(k, seed="all", ref="mean", spp="both"):
        """Retrieve normalized and absolute error for the same comparison."""
        return [ix[k, str(seed), ref, spp, n] for n in ("q", "rgb_rmse")]

    lines = [
        f"# {title} · Quality and uncertainty",
        "",
        "Each row compares the first method with the second on identical low-sample observations. Lower is better. "
        "q divides linear RGB RMSE by the raw error for the same input and reference. Negative differences and positive gains favor the first method. "
        "Each combined estimate gives equal weight to 20 parents after averaging paired training scores, three render seeds and the two sample counts. "
        "Brackets give unadjusted 95% paired percentile intervals from 10,000 parent resamples, seed 74010. W/T/L counts parent means with tolerance 10⁻⁷.",
        "",
        "[Every method](summary.csv) · [All differences and intervals](effects.csv) · [Parent scores](parent.csv.gz) · [Families](family.csv.gz) · [Observations](per-case.csv.gz) · [Matched pairs](paired.csv.gz) · [Traces](traces.csv.gz) · [Sensitivity](reference-sensitivity.csv.gz) · [Replay](REPLAY.md)",
        "",
        "## Prespecified comparisons",
        "",
        "The primary decision uses the combined q interval. The remaining rows retain all six secondary slots. Only mean-reference combined q enters the exact two-sided sign-flip tests. They assume exchangeability within parents. Holm uses 1 for the deferred slot solely in adjustment. A dash denotes no test or adjustment.",
        "",
        "| Slot | Candidate vs baseline | q pair | Δq [95%] | Gain % [95%] | W/T/L | Exact p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("primary", *"abcdef"):
        if k == "e":
            lines.append("| e | Development budget search deferred | — | — | — | — | — | — |")
            continue
        q, e = values(k)
        t = tests[k]
        title_pair = " vs ".join(NAMES[g] for g in keys[k])
        lines.append(
            f"| {k} | {title_pair} | {pair(q)} | {delta(q)} | {gain(q)} | {triple(q)} | {pstring(t['p_exact'])} | {pstring(t['p_holm'])} |"
        )
    lines += [
        "",
        f"Slot d uses the [development selection](../dev-pool.csv) \u0060{winner}\u0060. Each formal comparison has 120 observations. "
        "Intervals condition on the fitted checkpoints. No correction across descriptive breakdowns or claims of equivalence is implied.",
        "",
        "| Slot | RGB RMSE pair | ΔRGB RMSE [95%] | Gain % [95%] | W/T/L | Largest Δq by parent |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k in ENDPOINTS:
        q, e = values(k)
        lines.append(
            f"| {k} | {pair(e, 7)} | {delta(e, 7)} | {gain(e)} | {triple(e)} | {q['worst_parent']} ({num(q['worst_delta'])}) |"
        )
    lines += [
        "",
        "![Paired effects](forest.png)",
        "",
        "## Weighting, iteration and direct calls",
        "",
        "W changes only in the first contrast of each matched triple. S denotes scalar, W weighted and D direct. "
        "The frozen and guided OIDN loops use firefly weights at ρ = 0.75 and 0.5. The historical spatial 1k loop uses pooled weights at ρ = 0.125. "
        "All use K8 and αW = 0.9 for the spatial penalty. The historical spatial checkpoint differs from the E09 models.",
        "",
        "| Model | Metric | W vs S, Δ [95%] | S vs D, Δ [95%] | W vs D, Δ [95%] |",
        "|---|---|---:|---:|---:|",
    ]
    for label, contrast, prefix in (
        ("Frozen", "primary", "frozen"),
        ("Guided OIDN", "a", "oidn"),
        ("Spatial 1k", "spatial-weighted-scalar", "spatial"),
    ):
        for i, m in enumerate(("q", "RGB RMSE")):
            parts = [
                delta(values(k)[i], 5 + 2 * i)
                for k in (contrast, prefix + "-scalar-direct", prefix + "-weighted-direct")
            ]
            lines.append(f"| {label} | {m} | " + " | ".join(parts) + " |")
    lines += [
        "",
        "### Frozen FFDNet by sample count",
        "",
        "Each row uses 60 observations on the same 20 parents. These descriptive intervals do not replace the combined primary.",
        "",
        "| spp | Contrast | q pair | Δq [95%] | q gain % | RGB RMSE pair | ΔRGB RMSE [95%] | RGB gain % |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ("8", "32"):
        for k, label in (
            ("primary", "W vs S"),
            ("frozen-scalar-direct", "S vs D"),
            ("frozen-weighted-direct", "W vs D"),
        ):
            q, e = values(k, spp=s)
            lines.append(
                f"| {s} | {label} | {pair(q)} | {delta(q)} | {num(q['gain_pct'], 2)} | {pair(e, 7)} | {delta(e, 7)} | {num(e['gain_pct'], 2)} |"
            )
    lines += [
        "",
        "![Parent differences](parents.png)",
        "",
        "## Training seeds",
        "",
        "All four groups use σ = 15/255. The E09 scalar ρ = 1 identity control reproduces the direct input by construction and was verified on development. "
        "The scheduled E10 trained outputs are only direct and K8 firefly at ρ = 1 with the original conditioning. No scalar prediction has been imputed. "
        "Slot f changes training and input conditioning together. Slot b compares mixed conditioning packages under the loop. Slot c adds the loop to the same mixed spatial model.",
        "",
        "| Contrast | Training seed | Δq [95%] | q gain % | Parents W/T/L | ΔRGB RMSE [95%] | RGB gain % |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for k in (
        "f",
        "b",
        "c",
        "mixed-raw-uniform-single",
        "mixed-raw-spatial-single",
        "mixed-spatial-direct-frozen",
    ):
        for seed in (*SEEDS, "all"):
            q, e = values(k, seed)
            lines.append(
                f"| {k} | {seed} | {delta(q)} | {num(q['gain_pct'], 2)} | {triple(q)} | {delta(e, 7)} | {num(e['gain_pct'], 2)} |"
            )
    lines += [
        "",
        "## Regional errors and reference sensitivity",
        "",
        "Each row sums event counts and excess over 120 observations after averaging the three training seeds where applicable. "
        "Counts can therefore be fractional. Each sign shows **output total / persistent / new**, followed by summed excess luminance outside the tolerance. "
        "A sign reversal counts as new for its destination. Dim RMSE and signed bias use the reference bottom quartile. "
        "Highlights use the top percentile. Loss counts originally acceptable highlights that became too dark. "
        "The denominators and masks are recomputed for every target. [Definitions](../../../E08/e08-20261212-audit/REPRODUCE.md#scoring-contract) · [Unrounded scores](regional.csv)",
        "",
    ]
    regions = {(r["group"], r["reference"]): r for r in rows(out / "regional.csv")}
    for ref in REFS:
        lines += [
            "### " + ("Mean of A and B" if ref == "mean" else "Reference " + ref),
            "",
            "| Method | q | RGB RMSE | Positive T/P/N | Excess + | Negative T/P/N | Excess − | Dim RMSE | Dim bias | Highlight MAE | Lost / eligible |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        assert {g for g, t in regions if t == ref} == set(NAMES)
        for g in (
            "raw",
            FD,
            F + "scalar",
            F + "firefly",
            OD,
            O + "scalar",
            O + "firefly",
            winner,
            SD,
            S + "scalar",
            S + "pooled",
            "drunet/single",
            "bm3d/single",
            OPT,
            *[m + "/" + v for m in (RU, R, U, M) for v in ("single", "firefly")],
        ):
            v = regions[g, ref]

            def sign(k):
                """Show output, persistent and newly introduced flags with their excess."""
                return (
                    " / ".join(count(v[x + "_" + k]) for x in ("output", "persistent", "new"))
                    + " | "
                    + num(v["excess_" + k], 2)
                )

            parts = [
                NAMES[g],
                num(v["q"]),
                num(v["rgb_rmse"], 7),
                sign("pos"),
                sign("neg"),
                *[num(v[k], 7) for k in ("dim_rmse", "dim_bias", "highlight_mae")],
                count(v["lost_highlights"]) + " / " + count(v["eligible_highlights"]),
            ]
            lines.append("| " + " | ".join(parts) + " |")
        lines.append("")
    lines += [
        "## Matched examples",
        "",
        "Each pair shows the lowest and highest mean parent Δq and the most directional observation within each. A local change may disagree with the aggregate. "
        "For slot f the same location is shown for all seed pairs. Case and crop selection uses score differences, with no averaging of predictions. [Tile checksums and coordinates](crops.csv)",
        "",
    ]
    for k in ("primary", "a", "spatial-weighted-scalar", "f"):
        lines += ["![" + " vs ".join(NAMES[g] for g in keys[k]) + "](crops-" + k + ".png)", ""]
    markdown(out / "TABLES.md", lines)


def replay(out, title):
    """Present replay timings, individual trials and budget checks."""
    t = out / "timing"
    info = read(t / "verification.json")
    summary = [r for r in rows(t / "summary.csv") if r["reference"] == "mean"]
    paired = {
        (v["key"], v["metric"]): v
        for v in rows(t / "paired.csv")
        if v["reference"] == "mean" and v["baseline"] == KEYS[0]
    }
    scenes = [v for v in rows(t / "scenes.csv") if v["reference"] == "mean"]

    def ms(x):
        """Convert recorded seconds to milliseconds for display."""
        return num(1000 * float(x), 2)

    lines = [
        f"# {title} · Same-host timing",
        "",
        f"One Colab T4, {info['parents']} parent(s), three independent seeds per parent, six settings, one warmup and three timed repetitions per seed and setting. "
        f"All {info['timed_runs']} warm timings are included. Raw 32 spp is the repeated anchor. Other pipelines use 8 spp. "
        "The replay is descriptive and cannot answer deferred slot e.",
        "",
        "Every total includes rendering, downloads, statistics, maps, weights, setup of the per-frame filter, denoising, updates and synchronization. "
        "Scene loading, one-time model initialization, warmups and export are excluded. Non-render time is computed per trial before reduction. "
        "Independent component medians need not add to the median total. We take medians over repetitions and then seeds, and average parents. "
        "RGB RMSE uses the first timed native output, averaged over seeds and parents. All settings use the same reference for a parent. "
        "The K8 loops share individual-sample draws. Native direct filters use batched draws. Their identical-input controls are reported separately.",
        "",
        "[Trials](timing/timings.csv) · [Warmups](timing/warmups.csv) · [Traces](timing/traces.csv) · [Native errors](timing/native.csv) · [Components](timing/summary.csv) · [Paired intervals](timing/paired.csv) · [All scene misses](timing/scenes.csv) · [Verification](timing/verification.json)",
        "",
        "| Pipeline | Total ms | Render ms | Other ms | RGB RMSE | Δtime ms [95%] | ΔRGB RMSE [95%] | Time misses | Joint misses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in summary:
        k = v["key"]
        diff = rgb = "—"
        if k != KEYS[0]:
            r = paired[k, "total_s"]
            diff = ms(r["delta"]) + " [" + ms(r["lower"]) + ", " + ms(r["upper"]) + "]"
            rgb = delta(paired[k, "rgb_rmse"], 7)
        parts = [
            SHORT[k],
            *[ms(v[f]) for f in ("total_s", "render_s", "non_render_s")],
            num(v["rgb_rmse"], 7),
            diff,
            rgb,
            v["time_miss"],
            v["joint_miss"],
        ]
        lines.append("| " + " | ".join(parts) + " |")
    if info["parents"] == 1:
        lines += [
            "",
            "This engineering dry run uses a single media parent. Its degenerate intervals give no population inference.",
        ]
    else:
        lines += ["", "![Budget by scene](budget.png)"]
    lines += [
        "",
        "## Repeated anchor and drift",
        "",
        "Each round independently shuffles the 18 pipeline and seed combinations. Times below are seed medians within each round. "
        "Drift compares the third round with the first. Positive values mean slower. [All raw seed repetitions and order](timing/anchors.csv) · [All methods](timing/drift.csv)",
        "",
        "| Raw anchor by parent | Total 1 / 2 / 3 ms | Render 1 / 2 / 3 ms | Δrender ms | Δother ms |",
        "|---|---:|---:|---:|---:|",
    ]

    def seq(v, k):
        """Show all three repetition times in acquisition order."""
        return " / ".join(ms(v[k + "_rep" + str(j)]) for j in (1, 2, 3))

    for v in rows(t / "drift.csv"):
        if v["key"] == KEYS[0]:
            lines.append(
                f"| {v['parent']} | {seq(v, 'total_s')} | {seq(v, 'render_s')} | {ms(v['drift_render_s'])} | {ms(v['drift_non_render_s'])} |"
            )
    lines += [
        "",
        "| Pipeline | Render 1 / 2 / 3 ms | Δrender ms | Δother ms | Δtotal ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in summary:
        lines.append(
            f"| {SHORT[v['key']]} | {seq(v, 'render_s')} | {ms(v['drift_render_s'])} | {ms(v['drift_non_render_s'])} | {ms(v['drift_total_s'])} |"
        )
    lines += [
        "",
        "## Per-parent budget differences",
        "",
        "Signed differences are measured against each row’s raw time. Positive values are overruns. Markers indicate T for a time miss and E for an error miss. Either means a joint miss. A dash means both targets were met.",
        "",
        "| Parent | Anchor ms | Frozen once | Scalar | Firefly | OIDN | OptiX |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted({v["parent"] for v in scenes}):
        by = {v["key"]: v for v in scenes if v["parent"] == p}

        def entry(v):
            """Pair a total-time difference with its budget status."""
            status = ("T" if int(v["time_miss"]) else "") + ("E" if int(v["error_miss"]) else "")
            return ms(v["delta_total_s"]) + " " + (status or "–")

        lines.append(
            "| "
            + " | ".join([p, ms(by[KEYS[0]]["total_s"]), *[entry(by[k]) for k in KEYS[1:]]])
            + " |"
        )
    lines += [
        "",
        "## Identical-input checks",
        "",
        f"Both K8 pipelines agreed on each input and their first calls met the fixed RMS tolerance. {info['exact_e05']}/{info['identical_input']} inputs exactly matched the E05 low-sample beauty arrays. "
        f"The largest RMS difference was {info['max_stack_rms']:.4g}. The [paired first-call ledger](timing/identical.csv) uses the actual first call from each stack. It has no standalone timing and does not replace the native direct score.",
    ]
    markdown(out / "REPLAY.md", lines)


if __name__ == "__main__":
    split = sys.argv[1]
    Reader(split)
    out = REP / split
    title = "Locked test" if split == TEST else "Audit dry run"
    tables(out, title)
    replay(out, title)
