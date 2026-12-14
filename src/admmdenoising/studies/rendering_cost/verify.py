"""Independent export and analysis checks for the active E07 run only."""

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_table
from admmdenoising.paths import source_file

from .blocks import RECEIPTS, check_plan, verify
from .plan import (
    ART,
    OUT,
    ROOT,
    C,
    digest,
    filename,
    now,
    read_json,
    require,
    roster,
    schedule,
    sha256,
    write_json,
)
from .relock import corrected_draws


def rows(name):
    """Load a named CSV from this run’s evidence directory."""
    return read_table(OUT / (name + ".csv"))


def close(x, y, atol=1e-11):
    """Check an exported value against its reconstruction within tolerance."""
    assert abs(float(x) - float(y)) < atol, (x, y)


def check_plan_sources():
    """Verify the plan and worker source records against the active session."""
    key, plan, spec = check_plan()
    assert plan["seeds"] == corrected_draws(spec["draws"])
    for p, h in plan["files"].items():
        require(Path(p), h)
    require(OUT / "pilot.json", plan["pilot_sha256"])
    require(OUT / "attempts" / "execution-plan.json", plan["supersedes"])
    assert plan["methods"] == roster() == spec["methods"]
    # JSON records are key-sorted. Replay the RNG with the original config order.
    assert json.loads(json.dumps(schedule(roster()))) == spec["blocks"]
    run = read_json(OUT / "run.json")
    session = read_json(OUT / "session.json")
    assert session["endpoint"] == plan["session"]
    assert len(run["inputs"]) == 10 and set(run["inputs"]) == set(C["parents"])
    assert session["source"]["files"]["execution-plan.json"] == key
    for p, h in session["source"]["files"].items():
        local = (
            Path("src") / p
            if p.startswith("admmdenoising/")
            else Path(p)
            if p.startswith("configs/")
            else OUT / p
        )
        require(local, h)
    for p, h in run["renderer"].items():
        require(source_file(p), h)
    for p, h in spec["meshes"].items():
        require(ROOT / "assets" / p, h)
    for pid, v in run["inputs"].items():
        assert pid in C["parents"] and v["split"] == "audit-v2"
        require(ROOT / v["manifest"], v["manifest_sha256"])
        for p, h in v["files"].items():
            require(ROOT / "audit-v2" / pid / p, h)
    for model, filename0 in (("frozen", "frozen.pth"), ("1k-spatial", "spatial.pt")):
        assert session["assets"]["files"][filename0]
    assert session["assets"]["files"]["frozen.pth"] == spec["models"]["frozen"]
    assert (
        session["setup"]["drunet"]
        or spec["models"]["drunet"] in session["assets"]["files"].values()
    )
    assert read_json(OUT / "hardware.json") == plan["hardware"]
    assert (
        read_json(OUT / "session.json")["source"]["files"]["admmdenoising/e07_worker.py"]
        == plan["worker_sha256"]
    )
    return key, plan, spec


def exports():
    """Reopen completed blocks and recover measured times and method coverage."""
    key, plan, spec = check_plan_sources()
    time_rows = rows("timings")
    traces = rows("traces")
    warm = rows("warmups")
    resources = rows("resources")
    assert (
        len(time_rows) == 3150
        and len(traces) == 12960
        and len(warm) == 1050
        and len(resources) == 60
    )
    assert len({(r["block"], r["key"], r["repeat"], r["rep"]) for r in time_rows}) == 3150
    assert len({(r["block"], r["key"], r["repeat"], r["rep"], r["step"]) for r in traces}) == 12960
    assert {r["host"] for r in time_rows} == {plan["session"]}
    times = defaultdict(list)
    for r in time_rows:
        times[r["parent"], r["key"], r["repeat"]].append(float(r["total_s"]))
        close(
            sum(
                float(r[k])
                for k in (
                    "render_s",
                    "copy_s",
                    "stats_s",
                    "maps_s",
                    "weight_s",
                    "setup_s",
                    "denoiser_s",
                    "solver_sync_s",
                )
            ),
            r["total_s"],
        )
        m = plan["methods"][r["key"]]
        assert int(r["calls"]) == m["step"]
        assert (
            list(map(int, r["seeds"].split()))
            == plan["seeds"][r["parent"]][r["spp"] + "-" + r["repeat"]][r["mode"]]
        )
    assert len(times) == 1050 and all(len(v) == 3 for v in times.values())
    assert len(list(RECEIPTS.glob("*.json"))) == 60
    counts = Counter()
    first_start = []
    last_stop = []
    for block in spec["blocks"]:
        receipt = read_json(RECEIPTS / (block["id"] + ".json"))
        file = ART / "exports" / receipt["remote"]["file"]
        require(file, receipt["remote"]["sha256"])
        check = verify(file, block)
        assert all(receipt[k] == v for k, v in check.items())
        with np.load(file, allow_pickle=False) as f:
            d = json.loads(f["record"].tobytes())
        first_start.append(d["begin"])
        last_stop.append(d["post"]["utc"])
        assert d["post"]["utc"] <= receipt["verified"]
        counts.update({k: check[k] for k in ("arrays", "timed", "outputs", "pairs")})
        counts["bytes"] += file.stat().st_size
    assert counts["pairs"] == 240 and counts["timed"] == 3150 and counts["outputs"] == 1050
    assert all(stop < start for stop, start in zip(last_stop, first_start[1:]))
    assert datetime.fromisoformat(last_stop[-1]).timestamp() < plan["work_end_epoch"]
    coverage = dict(
        expected=plan["expected"],
        actual=dict(**counts, blocks=60, points=35, parents=10, quality=3150),
        timed_by_stage=dict(Counter(r["block"].split("-")[1] for r in time_rows)),
        start=first_start[0],
        finish=last_stop[-1],
        warmups=len(warm),
        timed_calls=len(traces),
        host=plan["session"],
        execution_plan=key,
    )
    return times, coverage


def metrics(times):
    """Recompute quality from archived pixels and match it to the timing records."""
    cases = rows("per-case")
    checks = {}
    parents = rows("quality")
    summary = rows("summary")
    assert len(cases) == 3150 and len(parents) == 1050 and len(summary) == 105
    ids = {(r["parent"], r["key"], r["repeat"], r["reference"]) for r in cases}
    assert len(ids) == 3150 and all(r["status"] == "verified" for r in cases)
    grouped = defaultdict(list)
    for r in cases:
        pid, k, rn, ref = r["parent"], r["key"], r["repeat"], r["reference"]
        close(r["total_s"], sorted(times[pid, k, rn])[1])
        close(r["q"], float(r["rgb_rmse"]) / float(r["raw_rgb_rmse"]))
        grouped[pid, k, ref].append(r)
        if pid != C["parents"][0] or rn != "1":
            continue
        if ref not in checks:
            with np.load(ROOT / "audit-v2" / pid / filename(0, 1)) as f:
                a = f["beauty"].astype(np.float64)
            with np.load(ROOT / "audit-v2" / pid / filename(0, 2)) as f:
                b = f["beauty"].astype(np.float64)
            x = {"mean": 0.5 * a + 0.5 * b, "A": a, "B": b}[ref]
            coeff = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            light = np.einsum("ijk,k->ij", x, coeff)
            checks[ref] = (
                x,
                coeff,
                light <= np.percentile(light, 25),
                light >= np.percentile(light, 99),
                set(),
            )
        target, coeff, low, high, tested = checks[ref]
        with np.load(r["prediction"], allow_pickle=False) as f:
            diff = f[r["prediction_sha256"]] - target
            raw = f[r["input_sha256"]] - target

        def rmse(z):
            """Calculate RMS directly over all residual components."""
            return np.sqrt(np.sum(z**2) / z.size)

        lum = np.einsum("ijk,k->ij", diff, coeff)
        for metric, value in dict(
            rgb_rmse=rmse(diff),
            raw_rgb_rmse=rmse(raw),
            q=rmse(diff) / rmse(raw),
            dim_rmse=rmse(lum[low]),
            highlight_rmse=rmse(lum[high]),
        ).items():
            close(r[metric], value)
        tested.add(k)
    assert set(checks) == {"mean", "A", "B"} and all(len(d[-1]) == 35 for d in checks.values())
    groups = defaultdict(list)
    for p in parents:
        v = grouped[p["parent"], p["key"], p["reference"]]
        assert len(v) == 3
        for measure in ("rgb_rmse", "q", "dim_rmse", "highlight_rmse"):
            close(p[measure], sum(float(x[measure]) for x in v) / 3)
        close(p["total_s"], sorted(float(x["total_s"]) for x in v)[1])
        groups[p["reference"], p["key"]].append(p)
    for row in summary:
        v = groups[row["reference"], row["key"]]
        assert len(v) == 10 and set(x["parent"] for x in v) == set(C["parents"])
        for measure in ("rgb_rmse", "q", "dim_rmse", "highlight_rmse", "total_s"):
            close(row[measure], sum(float(x[measure]) for x in v) / 10)
    return dict(
        scores=len(cases),
        fresh_metrics=105,
        first_scene=C["parents"][0],
        parent_summaries=len(parents),
        aggregate_summaries=len(summary),
    )


def pair_check():
    """Reconstruct paired effects and uncertainty from the exported observations."""
    pairs = rows("paired")
    assert len(pairs) == 11700
    assert len(
        {
            tuple(
                r[k]
                for k in (
                    "reference",
                    "parent",
                    "repeat",
                    "spp",
                    "contrast",
                    "candidate",
                    "baseline",
                )
            )
            for r in pairs
        }
    ) == len(pairs)
    effects = rows("effects")
    groups = defaultdict(lambda: defaultdict(list))
    for r in pairs:
        for level in (r["spp"], "both"):
            groups[r["reference"], r["contrast"], r["candidate"], r["baseline"], level][
                r["parent"]
            ].append(r)
        if r["contrast"] in ("penalty", "loop-vs-identical-first"):
            assert r["same_input"] == "True" and r["seed_a"] == r["seed_b"]
    draws = np.random.Generator(np.random.PCG64(74007)).choice(
        np.arange(10), (10000, 10), replace=True
    )
    check = 0
    for x in effects:
        assert x["complete"] == "True" and int(x["parents"]) == 10
        group = groups[x["reference"], x["contrast"], x["candidate"], x["baseline"], x["spp"]]
        assert sorted(group) == C["parents"]
        size = 6 if x["spp"] == "both" else 3
        assert all(len(g) == size for g in group.values())
        # Reconstruct each method's median time within budget before subtracting. The median of
        # paired differences generally gives another result.
        if x["metric"] == "total_s":

            def cost(v, arm):
                """Reduce an arm's timing records within each sample budget."""
                levels = sorted({z["spp"] for z in v})
                return sum(
                    sorted(float(z["total_s_" + arm]) for z in v if z["spp"] == s)[1]
                    for s in levels
                ) / len(levels)

            d = np.array([cost(group[p], "a") - cost(group[p], "b") for p in C["parents"]])
        else:
            d = np.array(
                [
                    sum(float(z[x["metric"] + "_delta"]) for z in group[p]) / size
                    for p in C["parents"]
                ]
            )
        close(x["delta"], d.mean())
        assert (int(x["wins"]), int(x["ties"]), int(x["losses"])) == (
            int(sum(d < -1e-7)),
            int(sum(abs(d) <= 1e-7)),
            int(sum(d > 1e-7)),
        )
        if x["reference"] == "mean" and x["metric"] in ("rgb_rmse", "q") and x["spp"] == "both":
            low, high = np.quantile(d[draws].mean(1), [0.025, 0.975])
            close(x["lo"], low)
            close(x["hi"], high)
            check += 1
    assert check == 130
    return dict(paired_rows=len(pairs), effects=len(effects), independent_intervals=check)


def budgets():
    """Verify time-budget comparisons and equivalent-quality alternatives."""
    points = rows("quality") + rows("summary")
    by_id = {(v["reference"], v["parent"], v["key"]): v for v in points}
    options = defaultdict(list)
    for r in points:
        if r["solver"] in ("raw", "single"):
            for family in (
                ["raw", "raw-or-single"]
                if r["solver"] == "raw"
                else [r["model"], "any-single", "raw-or-single"]
            ):
                options[r["reference"], r["parent"], family].append(r)
    eq = rows("equivalent-spp")
    assert len(eq) == 35 * 11 * 3 * 9
    for r in eq:
        ref, p = r["reference"], r["parent"]
        target = by_id[ref, p, r["candidate"]]
        good = [
            v
            for v in options[ref, p, r["pool"]]
            if float(v["rgb_rmse"]) <= float(target["rgb_rmse"])
        ]
        assert int(r["reached"]) == len(good)
        if good:
            assert min(int(v["spp"]) for v in good) == int(r["lowest_spp"])
            close(min(float(v["total_s"]) for v in good), r["fastest_s"])
            close(float(target["total_s"]) / float(r["fastest_s"]), r["qualifier_speedup_x"])
        else:
            assert (
                r["unreachable"] == "True" and not r["qualifier_speedup_x"] and r["fastest_s"] == ""
            )
    costs = rows("budgets")
    assert len(costs) == 35 * 11 * 3 * 4 and {r["anchor"] for r in costs} == set(C["budgets"])
    for r in costs:
        anchor = by_id[r["reference"], r["parent"], r["anchor"]]
        can = by_id[r["reference"], r["parent"], r["candidate"]]
        close(float(can["rgb_rmse"]) - float(anchor["rgb_rmse"]), r["delta_rgb_rmse"])
        diff = float(can["total_s"]) - float(anchor["total_s"])
        assert (r["fits"] == "True") == (diff <= 0)
        close(max(diff, 0.0), r["overrun_s"])
        assert bool(r["candidate_speedup_at_anchor_quality_x"]) == (float(r["delta_rgb_rmse"]) <= 0)
    return dict(budget_rows=len(costs), equivalent_rows=len(eq))


def main():
    """Combine plan, export, replay and analysis checks into the verification record."""
    times, cov = exports()
    out = dict(metrics=metrics(times), pairs=pair_check(), budgets=budgets())
    replay = read_json(OUT / "replay.json")
    assert all(r["ok"] for r in replay["keys"].values()) and len(replay["keys"]) == 35
    assert replay["plan"] == cov["execution_plan"]
    out.update(
        replay_settings=len(replay["keys"]),
        verified=now(),
        verification_source=sha256(Path(__file__)),
    )
    cov.update(
        status="same-day complete",
        missing=[],
        failed_cells=0,
        deferred_cells=0,
        interrupted_blocks_restarted=1,
        verified=cov["actual"]["timed"],
        planned=cov["expected"]["timed"],
    )
    write_json(OUT / "coverage.json", cov)
    write_json(OUT / "verification.json", out)
    print(cov, out, flush=True)


if __name__ == "__main__":
    main()
