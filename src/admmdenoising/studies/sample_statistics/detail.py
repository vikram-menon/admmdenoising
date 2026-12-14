"""Summaries for E03 regional errors, cost accounting and map diagnostics."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json
from admmdenoising.core.weights import LUMA

from .analysis import gains, make_groups, mean_by_case, take
from .maps import rgb2
from .run import paths
from .score import Cache, read_table, references, write_table


def regional(rep, metadata):
    """Missing masks are blank. Reductions preserve scene, spp, then image weights."""
    est = rep / "estimators"
    scopes = {
        "regions": (
            ["setting", "control"],
            [
                "zero_miss",
                "zero_dark",
                "dark",
                "shadow",
                "dim",
                "dim_low_variance",
                "highlight",
                "lowvar_miss",
                "correct_dark",
            ],
        ),
        "split-checks": (["model"], []),
        "map-diagnostics": (["model", "score"], []),
        "quadrants": (["setting", "control", "high_F", "high_G"], []),
        "sparse-regions": (["setting", "control", "zone", "p"], []),
    }
    for source, (cols, regions) in scopes.items():
        groups = defaultdict(list)
        for row in read_table(est / (source + ".csv")):
            if source in ("quadrants", "sparse-regions") and row["reference"] != "A":
                continue
            meta = metadata[row["case"]]
            row.update(take(meta, "layout", "spp", "split"))
            for spp in ("all", meta["spp"]):
                groups[meta["split"], row["reference"], spp, *(row[k] for k in cols)].append(row)
        output = []
        for (split, ref, spp, *args), rows in sorted(groups.items(), key=lambda item: str(item[0])):
            out = dict(
                split=split, reference=ref, spp=spp, **dict(zip(cols, args)), images=len(rows)
            )
            if regions:
                for m in regions:
                    out[m + "_images"] = sum(int(r[m + "_n"]) > 0 for r in rows)
                    out[m + "_pixels"] = sum(int(r[m + "_n"]) for r in rows)
                    for suffix in ("bias", "rmse", "positive_mean", "positive", "bright"):
                        key = m + "_" + suffix
                        if key in rows[0]:
                            if suffix in ("bright", "positive"):
                                for row in rows:
                                    row[key + "_rate"] = (
                                        float(row[key]) / int(row[m + "_n"]) if row[key] else None
                                    )
                                key += "_rate"
                            out[key] = mean_by_case(rows, key)
                for key in (
                    "surviving",
                    "new_positive",
                    "new_negative",
                    "negative_overshoot",
                    "lost_highlights",
                ):
                    out["total_" + key] = sum(int(r[key]) for r in rows)
            else:
                for k in rows[0]:
                    if k in cols + [
                        "case",
                        "U",
                        "V",
                        "proxy",
                        "layout",
                        "spp",
                        "split",
                        "reference",
                        "constant",
                    ]:
                        continue
                    use = rows
                    if source in ("quadrants", "sparse-regions") and k != "n":
                        use = [r for r in rows if int(r["n"])]
                    out[k] = mean_by_case(use, k)
                    if k.startswith("spearman_"):
                        out[k + "_images"] = sum(bool(r[k]) for r in rows)
            output.append(out)
        write_table(est / (source + "-summary.csv"), output)


def concentration_groups(art, rep, metadata):
    """Second-largest share strata use no additional prediction inputs or tuning."""
    out = []
    for case, e in metadata.items():
        src = art / "estimators" / case
        rec = read_json(src / "record.json")
        with np.load(e["input_path"]) as inputs:
            y = inputs["beauty"]
            lum = inputs["samples"] @ LUMA.astype(float)
        total = lum.sum(0)
        # The second-brightest share helps distinguish an isolated outlier from a pixel supported
        # by several bright rays.
        second = np.partition(lum, -2, axis=0)[-2]
        share = np.divide(second, total, where=total > 0, out=np.zeros_like(total))
        # Descriptive partition, declared before tabulating legacy.
        groups = {
            "none": total == 0,
            "below-10": (share < 0.1) & (total > 0),
            "10-to-25": (share >= 0.1) & (share < 0.25),
            "25-plus": share >= 0.25,
        }
        assert np.all(sum(groups.values()) == 1)
        with Cache(src / "arrays.npz") as z:
            get = lambda name: z[rec["aliases"]["score/" + name]]
            scores = {k: get(k) for k in ("ess", "variance", "relative-variance", "firefly")}
            for ref, target in references(e).items():
                raw = rgb2(y, target)
                for row in rec["rows"]:
                    if row["section"] != "estimators" or row["control"] not in (
                        "scalar",
                        "ess",
                        "variance",
                        "relative-variance",
                        "firefly",
                    ):
                        continue
                    mse = rgb2(z[row["pid"]], target)
                    for name, mask in groups.items():
                        n = int(mask.sum())
                        out.append(
                            dict(
                                case=case,
                                reference=ref,
                                setting=row["setting"],
                                control=row["control"],
                                second_share=name,
                                n=n,
                                raw_rmse=float(np.sqrt(raw[mask].mean())) if n else None,
                                rgb_rmse=float(np.sqrt(mse[mask].mean())) if n else None,
                                **{
                                    k: float(s[mask].mean()) if n else None
                                    for k, s in scores.items()
                                },
                            )
                        )
    write_table(rep / "estimators/concentration.csv", out)


def summarize_timing(rep):
    """Group recorded computation costs by estimator configuration."""
    groups = defaultdict(list)
    for r in read_table(rep / "estimators/timing.csv"):
        groups[r["split"], r["setting"], r["control"]].append(r)
    out = []
    for (split, sid, name), rows in sorted(groups.items()):
        v = dict(
            split=split,
            setting=sid,
            control=name,
            n=len(rows),
            calls=rows[0]["calls"],
            proxy="RGB-only proxy"
            if rows[0]["model"] == "oidn" and rows[0]["auxiliary_calls"] == "2"
            else "",
        )
        for k in (
            "score_seconds",
            "weight_seconds",
            "setup_seconds",
            "c_seconds",
            "denoiser_seconds",
            "solver_seconds",
            "total_seconds",
        ):
            v[k] = mean_by_case(rows, k)
        out.append(v)
    write_table(rep / "estimators/timing-summary.csv", out)


def centers(rep, preview):
    """Compare the frozen sensitivity center at fixed K, sigma, case and target."""
    for group in ["estimators"] if preview else ["estimators", "oracle"]:
        entries = defaultdict(dict)
        for row in read_table(rep / group / "per-case.csv"):
            if row["setting"] not in ("frozen-8", "frozen-8-alt"):
                continue
            for key in (
                "q",
                "rgb_rmse",
                "dim_rmse",
                "dim_low_variance_rmse",
                "highlight_rmse",
                "bright_outliers",
                "new_positive",
                "lost_highlights",
            ):
                row[key] = float(row[key])
            entries[row["split"], row["reference"], row["control"], row["setting"]][row["case"]] = (
                row
            )
        output = []
        for (split, ref, name, sid), rows in sorted(entries.items()):
            if sid != "frozen-8-alt":
                continue
            main = entries[split, ref, name, "frozen-8"]
            assert set(rows) == set(main)
            for (family, spp), sub in make_groups(rows.values()).items():
                output.append(
                    dict(
                        split=split,
                        reference=ref,
                        control=name,
                        family=family,
                        spp=spp,
                        rho=0.75,
                        baseline_rho=1.0,
                        **gains([(r, main[r["case"]]) for r in sub]),
                    )
                )
        write_table(rep / group / "center-sensitivity.csv", output)


def split_costs(rep):
    """Attach measured time and forward calls to every split-advantage contrast."""
    folder = rep / "estimators"
    q = {
        (r["split"], r["setting"], r["control"]): r
        for r in read_table(folder / "timing-summary.csv")
    }
    out = []
    for row in read_table(folder / "gains.csv"):
        if row["control"] != "split-advantage" or row["family"] != "all" or row["spp"] != "all":
            continue
        candidate, base = (
            q[row["split"], row["setting"], row[key]] for key in ("control", "baseline")
        )
        out.append(
            dict(
                **row,
                proxy=candidate["proxy"],
                candidate_calls=candidate["calls"],
                baseline_calls=base["calls"],
                candidate_seconds=candidate["total_seconds"],
                baseline_seconds=base["total_seconds"],
                time_ratio=float(candidate["total_seconds"]) / float(base["total_seconds"]),
            )
        )
    write_table(folder / "split-cost.csv", out)


def main():
    """Build regional, concentration and runtime diagnostics for the selected run."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    art, rep = paths(args.run_id)
    plan = read_json(rep / "run.json")
    meta = {e["case"]: e for e in plan["cases"]}
    preview = read_json(rep / "audit.json")["preview"]
    if preview:
        meta = {k: v for k, v in meta.items() if v["split"] == "development"}
    regional(rep, meta)
    summarize_timing(rep)
    split_costs(rep)
    centers(rep, preview)
    concentration_groups(art, rep, meta)


if __name__ == "__main__":
    main()
