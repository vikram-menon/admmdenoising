"""Compact reading tables. No new tuning or selections."""

from collections import defaultdict
from statistics import fmean

from .plan import AUDIT, DEV, REPORT, read_json, save_csv, verify_lock
from .verify import read


def digest():
    """Extract concise comparison tables from the full transfer results."""
    lock = verify_lock()
    registry = read_json(REPORT / "method-registry.json")
    ids = registry["aliases"]
    rows = {
        (r["split"], r["spp"], r["contrast"]): r
        for r in read(REPORT / "effects.csv")
        if r["reference"] == "mean"
    }
    matched = []
    selected = {}
    for split in (DEV, AUDIT):
        for spp in ("0", "8", "32"):
            for m in lock["supported"]:
                for k in (2, 3, 4, 8, 12):
                    name = ("fixed" if k in (3, 12) else "matched") + f"/{m}/k{k}/"
                    if (split, spp, name + "net") not in rows:
                        continue

                    def row(key):
                        """Look up the current split, sample budget and contrast together."""
                        return rows[split, spp, name + key]

                    out = dict(
                        split=split,
                        spp=spp,
                        model=m,
                        k=k,
                        rho=row("net")["rho"],
                        sigma_255=row("net")["sigma_255"],
                        primary=row("weighting")["primary"],
                        n=row("net")["observations"],
                        parents=row("net")["parents"],
                    )
                    for a, b, side in [
                        ("direct", "net", "baseline"),
                        ("scalar", "weighting", "baseline"),
                        ("firefly", "pooled-firefly", "baseline"),
                        ("flat", "pooled-flat", "baseline"),
                        ("pooled", "net", "candidate"),
                        ("guided", "guided-once", "baseline"),
                    ]:
                        for key in ("q", "rgb_rmse", "dim_rmse", "highlight_rmse", "s"):
                            out[a + "_" + key] = row(b)[side + "_" + key]
                    for effect in (
                        "iteration",
                        "weighting",
                        "net",
                        "guided-once",
                        "pooled-shuffle",
                        "pooled-flat",
                        "pooled-firefly",
                    ):
                        for key in (
                            "delta_q",
                            "gain_q",
                            "lo_delta_q",
                            "hi_delta_q",
                            "quality",
                            "wins",
                            "ties",
                            "losses",
                            "parent_wins",
                            "parent_ties",
                            "parent_losses",
                            "gain_rgb_rmse",
                            "gain_dim_rmse",
                            "gain_highlight_rmse",
                            "delta_lost_highlights",
                            "reference_changes",
                        ):
                            out[effect + "_" + key] = row(effect)[key]
                    out["weights_and_net_disagree"] = (
                        float(out["weighting_delta_q"]) * float(out["net_delta_q"]) < 0
                    )
                    matched.append(out)
                    for effect in (
                        "iteration",
                        "weighting",
                        "net",
                        "guided-once",
                        "pooled-shuffle",
                        "pooled-flat",
                        "pooled-firefly",
                    ):
                        selected[name + effect] = m
    save_csv(REPORT / "matched-summary.csv", matched)
    group = defaultdict(list)
    for r in read(REPORT / "by-group.csv.gz"):
        if (
            r["reference"] == "mean"
            and r["spp"] == "0"
            and r["scope"] == "parent"
            and r["contrast"] in selected
        ):
            group[r["split"], r["contrast"]].append(r)
    failures = []
    for (split, label), group_rows in sorted(group.items()):
        ordered = sorted(group_rows, key=lambda r: float(r["delta_q"]), reverse=True)
        worst = ordered[0]
        failures.append(
            dict(
                split=split,
                contrast=label,
                model=selected[label],
                parents=len(ordered),
                worse="|".join(r["name"] for r in ordered if float(r["delta_q"]) > 1e-7),
                max_delta_parent=worst["name"],
                largest_delta_q=worst["delta_q"],
                best_parent=ordered[-1]["name"],
                smallest_delta_q=ordered[-1]["delta_q"],
                dim_worse="|".join(r["name"] for r in ordered if float(r["delta_dim_rmse"]) > 0),
                highlight_worse="|".join(
                    r["name"] for r in ordered if float(r["delta_highlight_rmse"]) > 0
                ),
            )
        )
    save_csv(REPORT / "parent-failures.csv", failures)
    shortlist = [
        "raw",
        "alone/gmon",
        "alone/cap",
        "oidn/cap-only",
        "1k-spatial/cap-only",
        "oidn/gmon",
        "oidn/cap",
        "1k-spatial/cap",
        *[m + "/single" for m in lock["supported"]],
    ]
    tags = {ids[k]: k for k in shortlist}
    results = defaultdict(list)
    for r in read(REPORT / "per-case.csv.gz"):
        if r["reference"] == "mean" and r["method"] in tags:
            results[r["split"], r["spp"], tags[r["method"]]].append(r)
            # The zero key pools both sample counts for reporting. Keep the same rows in the
            # separate budget summaries above.
            results[r["split"], "0", tags[r["method"]]].append(r)
    out = []
    for (split, spp, alias), vals in sorted(results.items()):
        n = 120 if split == AUDIT else 60
        assert len(vals) == (n if spp == "0" else n // 2)
        record = dict(
            split=split,
            spp=spp,
            alias=alias,
            n=len(vals),
            calls=vals[0]["step"],
            method=vals[0]["method"],
            group_sizes="|".join(sorted({v["group_sizes"] for v in vals})),
        )
        for field in (
            "q",
            "rgb_rmse",
            "dim_rmse",
            "highlight_rmse",
            "dim_bias",
            "highlight_bias",
            "total_s",
            "denoiser_s",
            "conditioning_s",
            "preprocessing_s",
            "fraction_trimmed",
            "groups_removed_fraction",
        ):
            record[field] = fmean(float(v[field]) for v in vals) if vals[0][field] else None
        for field in (
            "pixels_trimmed",
            "changed_n",
            "changed_highlight_n",
            "lost_highlights",
            "raw_over_n",
            "target_over_n",
            "input_only_n",
            "target_only_n",
            "output_over_n",
        ):
            record[field] = sum(int(v[field]) for v in vals) if vals[0][field] else None
        out.append(record)
    save_csv(REPORT / "standalone.csv", out)


if __name__ == "__main__":
    digest()
