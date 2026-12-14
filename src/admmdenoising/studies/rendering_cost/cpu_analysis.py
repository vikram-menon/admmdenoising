"""Scene-balanced CPU frontiers, fixed comparisons and sample-cost estimates."""

import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .cpu_export import ATTEMPTS, RECEIPTS, check_block, collect, receipt
from .cpu_forecast import locked
from .cpu_plan import (
    ART,
    DESIGN,
    OUT,
    PARENTS,
    REPS,
    SCORES,
    TIMES,
    TOL,
    C,
    clock_state,
    keys_for,
    now,
    read_json,
    save_csv,
    sha256,
    write_json,
)
from .score import METRICS, REFS
from .stats import ci, draws, equivalent, frontier, paired

MEASURES = (*METRICS, "total_s", "inference_s")
LABELS = (
    "model",
    "method",
    "alias",
    "spp",
    "solver",
    "mode",
    "step",
    "conditioning",
    "sigma_255",
    "rho",
    "alpha",
    "guides",
    "tier",
    "role",
)
TIE = C["tie"]


def write(name, rows, base=OUT):
    """Write a named analysis table when measurements are available."""
    if rows:
        # DictWriter takes a single fixed column list, including where a measure is unavailable.
        keys = list(dict.fromkeys(k for r in rows for k in r))
        save_csv(base / (name + ".csv"), ({k: v.get(k) for k in keys} for v in rows))


def mdn(a):
    """Reduce repeated timings to a scalar median."""
    return float(np.median(a))


def avg(a):
    """Return the arithmetic mean of the supplied measurements."""
    return float(np.mean(a))


def level_coverage(plan, all_rows, h):
    """Reconcile planned workload tiers with completed blocks, interruptions and load checks."""
    spec = read_json(DESIGN)
    times = all_rows["timings"]
    keys = set((r["key"], r["parent"], r["repeat"], r["rep"]) for r in times)
    assert len(keys) == len(times)
    complete = []
    coverage = []
    missing = []
    for k, m in sorted(spec["methods"].items()):
        cells = [(p, r, j) for p, r, j in product(PARENTS, REPS, REPS) if (k, p, r, j) not in keys]
        status = "verified" if not cells else "partial" if len(cells) < 90 else "deferred"
        if not cells:
            complete.append(k)
        reason = (
            ""
            if not cells
            else (
                "not in pilot time allocation"
                if k not in plan["methods"]
                else "measured throughput or closeout reserve"
            )
        )
        coverage.append(
            dict(
                key=k,
                role=m["role"],
                tier=m["tier"],
                timed=90 - len(cells),
                missing=len(cells),
                predictions=(90 - len(cells)) // 3,
                status=status,
                reason=reason,
            )
        )
        missing.extend(dict(key=k, parent=p, repeat=r, rep=j, reason=reason) for p, r, j in cells)
    write("configuration-coverage", coverage)
    write("missing", missing)
    level = max(
        [i for i in range(1, 7) if set(keys_for(spec["methods"], i)) <= set(complete)] or [0]
    )

    def counts(role):
        """Summarize available measurements for one scheduled role."""
        selected = [r for r in coverage if r["role"] == role]
        n = sum(r["timed"] for r in selected)
        return dict(
            possible_settings=len(selected),
            complete_settings=sum(r["status"] == "verified" for r in selected),
            planned=sum(r["key"] in plan["methods"] for r in selected),
            attempted_settings=sum(r["timed"] > 0 for r in selected),
            timed=n,
            predictions=n // 3,
            scores=n,
            unmeasured=len(selected) * 90 - n,
        )

    retained = {
        r["attempt"] for r in [read_json(path) for path in (ART / "progress").glob("*.json")]
    }

    def lines(path):
        """Count recorded events, allowing a missing log for an unused stage."""
        return len(path.read_bytes().splitlines()) if path.exists() else 0

    retry = []
    for receipt_row in all_rows["resources"]:
        with np.load(receipt_row["path"], allow_pickle=False) as f:
            meta = json.loads(f["record"].tobytes())
        for r in meta["retries"]:
            retry.append(dict(block=meta["block"], **r, repeated=r["stop"] - r["start"]))
    rejected_pilots = []
    for path in sorted((ART / "pilot").glob("*/interference-*.json")):
        v = read_json(path)
        rejected_pilots.append(
            dict(
                path=path.as_posix(),
                sha256=sha256(path),
                timed=len(v.get("timed", {})),
                warmups=len(v.get("warmups", {})),
                acquisitions=sum(len(r["records"]) for r in v["acquisition"].values()),
                usage=v["usage"],
                after=v["after"],
            )
        )
    pilot = read_json(OUT / "pilot.json")
    workload = dict(
        warmups=sum(len(v["warmups"]) for v in pilot["parents"].values()),
        timed=sum(len(v["timed"]) for v in pilot["parents"].values()),
        acquisitions=sum(
            len(x["records"])
            for g in ("parents", "historical")
            for v in pilot[g].values()
            for x in v["acquisition"].values()
        ),
        compatibility=4,
        rejected=rejected_pilots,
    )
    attempts = []
    for d in sorted(ATTEMPTS.glob("*")):
        if not d.is_dir() or d.name in retained:
            continue
        err = (
            read_json(d / "error.json")
            if (d / "error.json").exists()
            else {"error": "Interrupted worker"}
        )
        rows = d / "rows.jsonl"
        attempts.append(
            dict(
                attempt=d.name,
                error=err["error"],
                partial_timing_rows=lines(rows),
                warmups=lines(d / "warmups.jsonl"),
            )
        )
    total_rows = sum(lines(d / "rows.jsonl") for d in ATTEMPTS.iterdir() if d.is_dir())
    assert total_rows == len(times) + sum(x["repeated"] for x in retry) + sum(
        x["partial_timing_rows"] for x in attempts
    )
    audit = dict(
        pilot=workload,
        windows=retry,
        all_attempted_timing_rows=total_rows,
        discarded=total_rows - len(times),
        discarded_blocks=attempts,
        load_checks=[
            json.loads(r)
            for r in (ART / "load-checks.jsonl").read_text(encoding="utf8").splitlines()
        ],
    )
    write_json(OUT / "load-audit.json", audit)
    cov = dict(
        status="same-day complete" if level >= 3 else "partial",
        run=C["id"],
        execution_plan=h,
        reported=clock_state(),
        initial_level=plan["initial_level"],
        verified_level=level,
        core=counts("core"),
        optional=counts("option"),
        extra_native_scalars=counts("control"),
        complete=complete,
        discarded_timing_rows=audit["discarded"],
        retried_windows=len(retry),
        workload_log="load-audit.json",
        pilot_retries=len(rejected_pilots),
        missing_ledger="missing.csv" if missing else None,
        archived_attempts=attempts,
        retained={k: len(v) for k, v in all_rows.items()},
        verified_seed_blocks=len(all_rows["resources"]),
        exports_bytes=sum(x["bytes"] for x in all_rows["resources"]),
        anchors_unavailable=[k for k in C["anchors"] if k not in complete],
        decisions="No quality-based exclusions. Partial settings excluded from full-parent comparisons.",
    )
    return cov


def summaries(rows, methods):
    """Combine repeats by scene before comparing methods across the full scene set."""
    grouped = defaultdict(list)
    for x in rows:
        grouped[x["reference"], x["parent"], x["key"]].append(x)
    data = {}
    for (ref, p, k), cases in sorted(grouped.items()):
        assert sorted(x["repeat"] for x in cases) == [1, 2, 3]
        m = methods[k]
        meta = {f: m[f] for f in LABELS}
        data[ref, p, k] = dict(
            key=k,
            reference=ref,
            parent=p,
            family=cases[0]["family"],
            **meta,
            parents=1,
            observations=3,
            # Average errors across independent renders. Use median times to limit the influence of
            # an unusually slow trial on a scene.
            **{v: avg([x[v] for x in cases]) for v in SCORES},
            **{v: mdn([x[v] for x in cases]) for v in TIMES},
        )
    for ref, k in product(REFS, sorted(methods)):
        pts = [data[ref, p, k] for p in PARENTS]
        row = dict(pts[0], family="ALL", parent="ALL", parents=len(PARENTS), observations=30)
        for v in (*SCORES, *TIMES):
            x = np.asarray([r[v] for r in pts])
            row[v] = float(x.mean())
            row[v + "_median"] = float(np.median(x))
            if v in MEASURES:
                row[v + "_lo"], row[v + "_hi"] = ci(x[draws(10)].mean(1))
        data[ref, "ALL", k] = row
    return data


def contrasts(methods):
    """No reference quality or time affects this contrast list."""
    candidates = []
    for key, m in sorted(methods.items()):
        s = m["spp"]
        model = m["model"]
        single = f"{model}/single@{s}"
        if m["step"] > 1:
            candidates.append(("iteration", key, key + "#first"))
            candidates.append(("vs-direct", key, single))
            if m["solver"] == "firefly":
                candidates.append(("weight", key, key.replace("/firefly", "/scalar")))
                candidates.append(("vs-batched-scalar", key, key.replace("/firefly", "/batched")))
            if m["solver"] == "scalar" and m["mode"] == "stack":
                candidates.append(("acquisition", key, key.replace("/scalar", "/batched")))
            if m["step"] == 8:
                candidates.append(("K8-vs-K2", key, key.replace("/k8/", "/k2/")))
            if model == "frozen":
                for other in ("oidn", "rgb"):
                    candidates.append(("loop-vs-" + other, key, f"{other}/single@{s}"))
        elif m["step"] == 1:
            candidates.append(("vs-raw", key, f"raw@{s}"))
            if model == "oidn":
                candidates.append(("guides", key, f"rgb/single@{s}"))
            if model != "frozen":
                candidates.append(("vs-frozen", key, f"frozen/single@{s}"))
    return [(name, a, b) for name, a, b in candidates if b.removesuffix("#first") in methods]


def sign(delta):
    """Classify a difference relative to the tie tolerance."""
    return int(delta > TIE) - int(delta < -TIE)


def pair_tables(rows, firsts, methods):
    """Match predictions and first calls and reduce their paired effects by scene."""
    cases = {(r["reference"], r["parent"], r["repeat"], r["key"]): r for r in rows}
    cases.update(
        {(r["reference"], r["parent"], r["repeat"], r["source"] + "#first"): r for r in firsts}
    )
    effects = []
    by_parent = []
    records = []
    overall = defaultdict(list)
    for name, a, b in contrasts(methods):
        s = methods[a]["spp"]
        assert methods[b.removesuffix("#first")]["spp"] == s
        for ref in REFS:
            metrics = METRICS if name == "iteration" else MEASURES
            ident = dict(reference=ref, contrast=name, candidate=a, baseline=b, spp=str(s))
            grouped = defaultdict(list)
            for p, i in product(PARENTS, REPS):
                x, y = cases[ref, p, i, a], cases[ref, p, i, b]
                same = x["input_sha256"] == y["input_sha256"]
                if name in ("weight", "iteration") or (
                    name == "K8-vs-K2" and methods[a]["mode"] == "stack"
                ):
                    assert same
                point = dict(
                    **ident,
                    parent=p,
                    repeat=i,
                    same_input=same,
                    input_a=x["input_sha256"],
                    input_b=y["input_sha256"],
                    prediction_a=x["prediction_sha256"],
                    prediction_b=y["prediction_sha256"],
                )
                for v in metrics:
                    point.update({v + "_a": x[v], v + "_b": y[v], v + "_delta": x[v] - y[v]})
                records.append(point)
                grouped[p].append(point)
            for v in metrics:
                reduce = mdn if v.endswith("_s") else avg
                for p in PARENTS:
                    sample = grouped[p]
                    u = reduce([r[v + "_a"] for r in sample])
                    w = reduce([r[v + "_b"] for r in sample])
                    same = sum(r["same_input"] for r in sample)
                    row = dict(
                        **ident,
                        parent=p,
                        metric=v,
                        candidate_mean=u,
                        baseline_mean=w,
                        delta=u - w,
                        gain_pct=100 * (1 - u / w) if w > 0 else None,
                        same_input=same,
                        observations=3,
                    )
                    by_parent.append(row)
                    overall[ref, name, a, b, str(s), v].append(row)
    # The both-spp entries are secondary summaries of the same contrasts with equal spp weights.
    merged = defaultdict(list)
    for (ref, name, a, b, s, v), entry in overall.items():
        if s in ("8", "32"):
            merged[
                ref,
                name,
                a.split("@")[0],
                b.split("@")[0] + ("#first" if name == "iteration" else ""),
                "both",
                v,
            ].append(entry)
    for k, vals in merged.items():
        if len(vals) == 2:
            overall[k] = [
                dict(
                    parent=x["parent"],
                    candidate_mean=(x["candidate_mean"] + y["candidate_mean"]) / 2,
                    baseline_mean=(x["baseline_mean"] + y["baseline_mean"]) / 2,
                    same_input=x["same_input"] + y["same_input"],
                    observations=6,
                )
                for x, y in zip(*vals, strict=True)
            ]
    for (ref, name, a, b, s, v), entry in sorted(overall.items()):
        assert [r["parent"] for r in entry] == PARENTS
        x = np.asarray([r["candidate_mean"] for r in entry])
        y = np.asarray([r["baseline_mean"] for r in entry])
        values = paired(x, y)
        worst = PARENTS[int(np.argmax(x - y))]
        effects.append(
            dict(
                reference=ref,
                contrast=name,
                candidate=a,
                baseline=b,
                spp=s,
                metric=v,
                observations=sum(r["observations"] for r in entry),
                parents=10,
                identical_inputs=sum(r["same_input"] for r in entry),
                **values,
                worst_parent=worst,
                median_delta=mdn(x - y),
            )
        )
    return records, by_parent, effects


def sensitivity(effects):
    """Compare effect directions across the two references and their mean."""
    rows = defaultdict(dict)
    for r in effects:
        if r["metric"] in METRICS:
            key = tuple(r[x] for x in ("contrast", "candidate", "baseline", "spp", "metric"))
            rows[key][r["reference"]] = r["delta"]
    return [
        dict(
            contrast=k[0],
            candidate=k[1],
            baseline=k[2],
            spp=k[3],
            metric=k[4],
            **v,
            reversal=any(sign(v[a]) * sign(v[b]) < 0 for a, b in product(REFS, REFS)),
            direction_change=len(set(map(sign, v.values()))) > 1,
        )
        for k, v in sorted(rows.items())
    ]


def costs(data, methods):
    """Find nondominated methods and compare errors under matched time budgets."""
    budget = []
    winners = []
    front = []
    eq = []
    for ref, p in product(REFS, [*PARENTS, "ALL"]):
        pts = [data[ref, p, k] for k in sorted(methods)]
        pareto = frontier(pts)
        for x in pts:
            key = x["key"]
            dominated = [
                t["key"]
                for t in pts
                if t["total_s"] < x["total_s"] and t["rgb_rmse"] < x["rgb_rmse"]
            ]
            front.append(
                dict(
                    reference=ref,
                    parent=p,
                    key=key,
                    role=x["role"],
                    step=x["step"],
                    spp=x["spp"],
                    rgb_rmse=x["rgb_rmse"],
                    total_s=x["total_s"],
                    on_frontier=key in pareto,
                    strictly_dominated_by=" ".join(dominated),
                )
            )
            if x["step"]:
                others = [t for t in pts if t["key"] != key]
                pools = {
                    "raw": [t for t in others if not t["step"]],
                    "oidn": [t for t in others if t["step"] == 1 and t["model"].startswith("oidn")],
                    "all-other": others,
                }
                for pool, candidates in pools.items():
                    eq.append(
                        dict(
                            reference=ref,
                            parent=p,
                            candidate=key,
                            pool=pool,
                            **equivalent(x, candidates),
                        )
                    )
        for key in C["anchors"]:
            if key not in methods:
                winners.append(dict(reference=ref, parent=p, anchor=key, available=False))
                continue
            anchor = data[ref, p, key]
            feasible = [t for t in pts if t["total_s"] <= anchor["total_s"]]
            best = min(feasible, key=lambda r: (r["rgb_rmse"], r["total_s"], r["key"]))
            winners.append(
                dict(
                    reference=ref,
                    parent=p,
                    anchor=key,
                    available=True,
                    budget_s=anchor["total_s"],
                    anchor_rgb_rmse=anchor["rgb_rmse"],
                    best=best["key"],
                    best_s=best["total_s"],
                    best_rgb_rmse=best["rgb_rmse"],
                    feasible=len(feasible),
                )
            )
            for x in pts:
                dt = x["total_s"] - anchor["total_s"]
                de = x["rgb_rmse"] - anchor["rgb_rmse"]
                budget.append(
                    dict(
                        reference=ref,
                        parent=p,
                        anchor=key,
                        candidate=x["key"],
                        lowest_error_fit=best["key"],
                        budget_s=anchor["total_s"],
                        candidate_s=x["total_s"],
                        delta_s=dt,
                        overrun_s=max(0.0, dt),
                        utilization=x["total_s"] / anchor["total_s"],
                        fits=dt <= 0,
                        improves_error=de < -TIE,
                        meets_both=dt <= 0 and de < -TIE,
                        speedup_if_quality_met=anchor["total_s"] / x["total_s"]
                        if de <= 0
                        else None,
                        **{
                            k + "_" + m: val
                            for m in ("rgb_rmse", "dim_rmse", "highlight_rmse")
                            for k, val in [
                                ("candidate", x[m]),
                                ("anchor", anchor[m]),
                                ("delta", x[m] - anchor[m]),
                            ]
                        },
                    )
                )
    detail = defaultdict(list)
    for r in budget:
        if r["parent"] != "ALL":
            detail[r["reference"], r["anchor"], r["candidate"]].append(r)
    summary = []
    for r in budget:
        if r["parent"] != "ALL":
            continue
        ref, b, k = r["reference"], r["anchor"], r["candidate"]
        parents = detail[ref, b, k]
        row = dict(
            **r,
            parents=10,
            overruns=sum(not v["fits"] for v in parents),
            both_count=sum(v["meets_both"] for v in parents),
            lowest_error_fit_count=sum(v["lowest_error_fit"] == k for v in parents),
            time_misses=" ".join(v["parent"] for v in parents if not v["fits"]),
            no_strict_improvement=" ".join(v["parent"] for v in parents if not v["improves_error"]),
            misses=" ".join(v["parent"] for v in parents if not v["meets_both"]),
        )
        for v in ("rgb_rmse", "dim_rmse", "highlight_rmse", "total_s"):
            x = np.array([data[ref, p, k][v] for p in PARENTS])
            y = np.array([data[ref, p, b][v] for p in PARENTS])
            row.update({v + "_" + s: a for s, a in paired(x, y).items()})
            row[v + "_worst_parent"] = PARENTS[int(np.argmax(x - y))]
        summary.append(row)
    return front, eq, budget, summary, winners


def extra_spp(data, methods, trial_rows):
    """Convert additional solver time to equivalent samples using measured render slopes."""
    times = defaultdict(lambda: defaultdict(list))
    for row in trial_rows:
        times[row["parent"], row["key"]][row["repeat"]].append(row["total_s"])
    out = []
    for p in PARENTS:
        for key, m in sorted(methods.items()):
            if m["step"] < 2:
                continue
            s = m["spp"]
            one = f"{m['model']}/single@{s}"
            low, high = f"raw@{s}", f"raw@{s * 2}"
            ct = data["mean", p, key]["total_s"]
            dt = ct - data["mean", p, one]["total_s"]
            row = dict(
                parent=p,
                key=key,
                spp=s,
                direct=one,
                loop_s=ct,
                direct_s=ct - dt,
                extra_s=dt,
                raw_low=s,
                raw_high=s * 2,
                timing_reversal=dt <= 0,
            )
            if high not in methods or low not in methods:
                out.append(dict(**row, flag="missing raw interval", stable=False))
                continue
            a, b = [data["mean", p, k]["total_s"] for k in (low, high)]
            # The change from s to 2s costs s extra samples. Use this local slope so fixed render
            # overhead cancels in the estimate.
            slope = (b - a) / s
            trial_mad = [
                mdn([abs(t - baseline) for g in times[p, k].values() for t in g])
                for k, baseline in ((low, a), (high, b))
            ]
            seed_delta = [mdn(times[p, high][i]) - mdn(times[p, low][i]) for i in REPS]
            unstable = min(seed_delta) <= 0 or b - a <= 2 * sum(trial_mad)
            flags = []
            if slope <= 0:
                flags.append("nonpositive slope")
            if unstable:
                flags.append("unstable slope")
            if dt <= 0:
                flags.append("timing reversal")
            out.append(
                dict(
                    **row,
                    raw_low_s=a,
                    raw_high_s=b,
                    seconds_per_spp=slope,
                    seed_delta_min_s=min(seed_delta),
                    twice_mad_s=2 * sum(trial_mad),
                    estimated_extra_spp=dt / slope if slope > 0 else None,
                    flag=", ".join(flags) or "ok",
                    stable=not flags,
                )
            )
    by_key = []
    for key in sorted(set(x["key"] for x in out)):
        rows = [x for x in out if x["key"] == key]
        a = [x["estimated_extra_spp"] for x in rows if x["stable"]]
        vals = [x["estimated_extra_spp"] for x in rows if x.get("estimated_extra_spp") is not None]
        by_key.append(
            dict(
                key=key,
                parents=len(rows),
                stable=len(a),
                flagged=len(rows) - len(a),
                stable_median=mdn(a) if a else None,
                stable_mean=avg(a) if a else None,
                stable_min=min(a, default=None),
                stable_max=max(a, default=None),
                all_positive_slope_median=mdn(vals) if vals else None,
                median_extra_s=mdn([x["extra_s"] for x in rows]),
            )
        )
    return out, by_key


def analyze():
    """Build coverage, error, timing and sample-cost tables from accepted CPU blocks."""
    h, plan = locked()
    rows = collect(h, plan)
    coverage = level_coverage(plan, rows, h)
    write_json(OUT / "coverage.json", coverage)
    valid = set(coverage["complete"])
    methods = {k: m for k, m in plan["methods"].items() if k in valid}
    write("timings", rows["timings"])
    write(
        "inference-only",
        [
            {
                k: r[k]
                for k in (
                    "block",
                    "parent",
                    "repeat",
                    "rep",
                    "key",
                    "inference_s",
                    "preprocess_s",
                    "stats_s",
                    "maps_s",
                    "weight_s",
                    "setup_s",
                    "denoiser_s",
                    "solver_sync_s",
                    "calls",
                )
            }
            for r in rows["timings"]
            if r["calls"]
        ],
    )
    for k in ("warmups", "drift", "resources", "traces"):
        write(k, rows[k])
    write("per-case", rows["quality"])
    write("matched-first", rows["first"])
    if not methods:
        print("Partial only, no complete configurations", flush=True)
        return
    chosen = [v for v in rows["quality"] if v["key"] in methods]
    firsts = [v for v in rows["first"] if v["source"] in methods]
    data = summaries(chosen, methods)
    write("quality", [r for r in data.values() if r["parent"] != "ALL"])
    write("summary", [r for r in data.values() if r["parent"] == "ALL"])
    pairs, by_parent, effects = pair_tables(chosen, firsts, methods)
    write("paired", pairs)
    write("by-parent", by_parent)
    write("effects", effects)
    write("reference-sensitivity", sensitivity(effects))
    front, eq, budget, summary, winners = costs(data, methods)
    for name, table in (
        ("frontier", front),
        ("equivalent-spp", eq),
        ("budgets", budget),
        ("budget-summary", summary),
        ("budget-winners", winners),
    ):
        write(name, table)
    breaks, estimates = extra_spp(data, methods, rows["timings"])
    write("break-even", breaks)
    write("break-even-summary", estimates)
    anchors = rows["drift"]
    drift = []
    for a, b in zip(anchors[::2], anchors[1::2], strict=True):
        assert a["block"] == b["block"] and a["seed"] == b["seed"]
        frac = b["total_s"] / a["total_s"] - 1
        drift.append(
            dict(
                block=a["block"],
                parent=a["scene"],
                begin_s=a["total_s"],
                end_s=b["total_s"],
                change_pct=100 * frac,
                flag=abs(frac) > C["drift_fraction"],
            )
        )
    write("drift-by-block", drift)
    coverage.update(
        analysis=dict(
            effects=len(effects),
            pairs=len(pairs),
            parents=len(by_parent),
            frontiers=len(front),
            budgets=len(budget),
            equivalents=len(eq),
            breaks=len(breaks),
        )
    )
    write_json(OUT / "coverage.json", coverage)
    print(coverage["status"], coverage["analysis"], clock_state(), flush=True)


if __name__ == "__main__":
    analyze()
