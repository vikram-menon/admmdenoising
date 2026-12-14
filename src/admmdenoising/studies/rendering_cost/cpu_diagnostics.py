"""Derived checks on the frozen ledgers. No timing, inference or selection."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .cpu_analysis import write
from .cpu_forecast import locked
from .cpu_plan import ART, ORIGINAL, OUT, C, read_json, sha256, write_json
from .cpu_verify import ORDER, TARGETS, TOL, rows, same, yes


def changes():
    """Flag local sign changes in addition to the global effects report."""
    results = []
    counts = {}
    for file, category, fields in (
        ("by-parent", "paired", ("contrast", "candidate", "baseline", "spp", "parent", "metric")),
        ("budgets", "budget", ("anchor", "candidate", "parent")),
    ):
        vals = defaultdict(dict)
        for r in rows(file):
            if r.get("metric", "").endswith("_s"):
                continue
            if file == "budgets":
                for metric in ("rgb_rmse", "dim_rmse", "highlight_rmse"):
                    vals["budget", r["candidate"], r["anchor"], "absolute", r["parent"], metric][
                        r["reference"]
                    ] = float(r["delta_" + metric])
            else:
                vals[tuple(r[k] for k in fields)][r["reference"]] = float(r["delta"])
        counts[category] = dict(compared=len(vals), reversals=0, tie_changes=0)
        for (name, k, b, s, p, m), v in vals.items():
            assert set(v) == set(TARGETS)
            signs = {int(x > TOL) - int(x < -TOL) for x in v.values()}
            if len(signs) == 1:
                continue
            flip = 1 in signs and -1 in signs
            counts[category]["reversals" if flip else "tie_changes"] += 1
            results.append(
                dict(
                    contrast=name,
                    candidate=k,
                    baseline=b,
                    spp=s,
                    parent=p,
                    metric=m,
                    reversal=flip,
                    **v,
                )
            )
    write("local-reference-changes", results)
    return counts


def time_sensitivity(timings, keys):
    """One pass per repetition index using all scenes and all seeds, never reselecting images."""
    by = defaultdict(dict)
    for v in timings:
        by[v["key"], v["parent"], int(v["repeat"])][int(v["rep"])] = float(v["total_s"])
    errors = {
        (x["reference"], x["parent"], x["key"]): float(x["rgb_rmse"])
        for name in ("quality", "summary")
        for x in rows(name)
    }
    original = {
        (x["reference"], x["parent"], x["anchor"]): x["best"]
        for x in rows("budget-winners")
        if yes(x["available"])
    }
    times = {}
    for key in keys:
        for p in ORDER:
            z = [by[key, p, r] for r in (1, 2, 3)]
            assert all(set(x) == {1, 2, 3} for x in z)
            primary = median(median(x.values()) for x in z)
            times[p, key] = [primary] + [median(x[j] for x in z) for j in (1, 2, 3)]
        times["ALL", key] = [fmean(times[p, key][j] for p in ORDER) for j in range(4)]
    for name in ("quality", "summary"):
        for r in rows(name):
            same(times[r["parent"], r["key"]][0], r["total_s"])
    changes = []
    for p, anchor in product((*ORDER, "ALL"), C["anchors"]):
        if anchor not in keys:
            continue
        best = []
        for i in range(4):
            candidates = [k for k in keys if times[p, k][i] <= times[p, anchor][i]]
            choice = min(candidates, key=lambda k: (errors["mean", p, k], times[p, k][i], k))
            best.append(choice)
        assert best[0] == original["mean", p, anchor]
        a, b = (original[r, p, anchor] for r in ("A", "B"))
        changes.append(
            dict(
                parent=p,
                anchor=anchor,
                primary=best[0],
                rep1=best[1],
                rep2=best[2],
                rep3=best[3],
                time_change=len(set(best)) > 1,
                A=a,
                B=b,
                reference_change=len({best[0], a, b}) > 1,
            )
        )
    write("budget-sensitivity", changes)
    return {
        g: dict(
            n=len(sub),
            time_changes=sum(r["time_change"] for r in sub),
            reference_changes=sum(r["reference_change"] for r in sub),
        )
        for g, sub in (
            ("aggregate", [r for r in changes if r["parent"] == "ALL"]),
            ("scene", [r for r in changes if r["parent"] != "ALL"]),
        )
    }


def stats(values):
    """Summarize the observed range and central tendency of a diagnostic."""
    v = list(map(float, values))
    return dict(min=min(v), median=median(v), mean=fmean(v), max=max(v))


def overhead():
    """Track timing drift for the same input throughout the run."""
    x = rows("drift")
    d = rows("drift-by-block")
    assert len({r["input_sha256"] for r in x}) == 1
    assert len(x) == 2 * len(d)
    # The before and after probes use the same input. Their change measures timing drift across the
    # block rather than differences between scenes.
    for a, b, w in zip(x[::2], x[1::2], d, strict=True):
        assert (
            a["side"] == "before"
            and b["side"] == "after"
            and a["block"] == b["block"] == w["block"]
        )
        change = float(b["total_s"]) / float(a["total_s"]) - 1
        same(change * 100, w["change_pct"])
        assert yes(w["flag"]) == (abs(change) > C["drift_fraction"])
    resources = rows("resources")
    return dict(
        drift_s=stats(r["total_s"] for r in x),
        drift_change_pct=stats(r["change_pct"] for r in d),
        flagged=[r["block"] for r in d if yes(r["flag"])],
        peak_rss_bytes=max(int(r["peak_bytes"]) for r in resources),
        process_cores=stats(r["process_cores"] for r in resources),
        outside_cores=stats(r["external_cores"] for r in resources),
        cold_scene_pair_s=stats(
            r["scene_init_s"] for r in resources if float(r["scene_init_s"]) > 0
        ),
    )


def component_check(times):
    """Reconcile reported subtotals with individual timed components."""
    m = defaultdict(lambda: defaultdict(list))
    for r in times:
        m[r["key"], r["parent"]][r["repeat"]].append(r)
    by = defaultdict(list)
    all_rows = rows("component-shares")
    cols = ("render_s", "copy_s", "stats_s", "map_w_s", "setup_s", "denoiser_s", "solver_s")
    for r in all_rows:
        if r["parent"] == "ALL":
            continue
        x = m[r["key"], r["parent"]]
        t = median(median(float(a["total_s"]) for a in b) for b in x.values())
        selected = [a for b in x.values() for a in b if float(a["total_s"]) == t]
        assert any(
            all(
                abs(float(r[k]) - v) < 1e-11
                for k, v in zip(
                    cols,
                    (
                        float(a["render_s"]),
                        float(a["copy_s"]),
                        float(a["stats_s"]),
                        float(a["maps_s"]) + float(a["weight_s"]),
                        float(a["setup_s"]),
                        float(a["denoiser_s"]),
                        float(a["solver_sync_s"]),
                    ),
                    strict=True,
                )
            )
            for a in selected
        )
        same(t, r["total_s"])
        by[r["key"]].append(r)
    for r in all_rows:
        if r["parent"] != "ALL":
            continue
        grp = by[r["key"]]
        assert len(grp) == 10
        for k in (*cols, "total_s"):
            same(r[k], fmean(float(a[k]) for a in grp))
    return len(all_rows)


def check_grid(timings, keys):
    # Same draw IDs alone cannot certify matching when the renderer changes output channels.
    """Check matched input identity and completeness across timed methods."""
    groups = defaultdict(list)
    for v in timings:
        k = v["key"]
        if k in keys:
            mode = "native" if "/k" not in k or "/batched" in k else "stack"
            groups[v["block"], k.split("@")[1], mode].append(v)
    for g in groups.values():
        assert len({x["input_sha256"] for x in g}) == 1
        assert len({x["guide_sha256"] for x in g if x["guide_sha256"]}) <= 1
    mult = Counter(r["key"] for r in timings)
    assert all(mult[k] == 90 for k in keys)
    traces = rows("traces")
    safety = {
        k: stats(x[k] for x in traces if x[k])
        for k in (
            "clipped",
            "negative",
            "above_white",
            "primal_rms",
            "dual_rms",
            "u_change_rms",
            "z_change_rms",
        )
    }
    return dict(
        identical_input_groups=len(groups),
        total_s=sum(float(x["total_s"]) for x in timings),
        trace_ranges=safety,
        w_min=min(float(x["w_min"]) for x in timings if x["w_min"]),
        w_max=max(float(x["w_max"]) for x in timings if x["w_max"]),
        w_mean_max_error=max(
            abs(float(x["w_mean"]) - (0.25 if x["key"].startswith("oidn/") else 0.75))
            for x in timings
            if x["w_mean"]
        ),
    )


def main():
    """Run diagnostics only on measurements covered by the verified plan."""
    h, plan = locked()
    verified = read_json(OUT / "verification.json")
    assert verified["lock"] == h and verified["status"] == "passed"
    timings = rows("timings")
    keys = verified["complete"]
    checks = dict(
        lock=h,
        source=sha256(Path(__file__)),
        grid=check_grid(timings, keys),
        resources=overhead(),
        components=component_check(timings),
        local_signs=changes(),
        sensitivity=time_sensitivity(timings, keys),
    )
    write_json(OUT / "diagnostics.json", checks)
    print(checks["sensitivity"], checks["local_signs"], "components", checks["components"])


if __name__ == "__main__":
    main()
