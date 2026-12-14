"""Offline scoring and paired timing diagnostics. Never use this table for method selection."""

import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from admmdenoising.paths import source_file

from .data import (
    ART,
    AUDIT,
    LIMIT,
    REFS,
    REP,
    TEST,
    V7,
    C,
    Reader,
    check,
    digest,
    hashes,
    read,
    rows,
    sha256,
    state,
    table,
    write,
)
from .stats import effect

KEYS = C["timing"]["jobs"]
RAW, ONCE, SCALAR, WEIGHTED, OIDN, OPTIX = KEYS
COMPONENTS = (
    "render_s",
    "copy_s",
    "stats_s",
    "maps_s",
    "weight_s",
    "setup_s",
    "denoiser_s",
    "solver_sync_s",
)
TIMES = ("total_s", "non_render_s", *COMPONENTS)
MEASURED = ("total_s", "render_s", "non_render_s", "rgb_rmse")


def median(v):
    """Reduce repeated runtimes to their median."""
    return float(np.median(v))


def rms(a, b):
    """Measure RGB disagreement after promoting the subtraction to double precision."""
    return float(np.mean(np.square(a.astype(float) - b)) ** 0.5)


def check_block(data, b, spec):
    """Check a returned timing block against its design and locked inputs."""
    split = data.split
    out = REP / split
    key = b["id"]
    pid = b["parent"]
    receipt = read(out / "exports" / (key + ".json"))
    file = ART / split / "exports" / (key + ".npz")
    check(file, receipt["sha256"])
    with np.load(file, allow_pickle=False) as inp:
        d = json.loads(inp["record"].tobytes())
        images = {k: inp[k] for k in inp.files if k != "record"}
    assert all(
        digest(a) == h
        and a.shape == (256, 256, 3)
        and np.isfinite(a).all()
        and a.dtype == np.float32
        for h, a in images.items()
    )
    assert d["lock"] == data.lock and d["design"] == sha256(out / "design.json")
    assert d["plan"] == sha256(out / "optix-plan.json") and (d["parent"], d["name"]) == (pid, key)
    hw = read(REP / AUDIT / "hardware.json")
    for k in (
        "gpu",
        "cpu",
        "cpus",
        "variant",
        "versions",
        "tf32",
        "oidn_threads",
        "torch_threads",
        "env",
        "oidn",
        "optix",
        "source",
    ):
        assert d["hardware"][k] == hw[k], k
    assert hw["source"] == spec["worker"] == sha256(source_file("e07_worker.py"))
    assert hw["gpu"].startswith("Tesla T4") and hw["tf32"] is False
    assert len(d["warmups"]) == 18 and {(r["key"], r["render_repeat"]) for r in d["warmups"]} == {
        (k, j) for k in KEYS for j in (1, 2, 3)
    }
    assert all(
        r["seconds"] > 0 and r["calls"] == spec["methods"][r["key"]]["step"] for r in d["warmups"]
    )
    assert [[r["key"], r["render_repeat"], r["rep"]] for r in d["records"]] == b["jobs"]
    assert len(d["records"]) == len(set(map(tuple, b["jobs"]))) == 54
    assert all(
        set(map(tuple, b["jobs"][j * 18 : j * 18 + 18]))
        == {(k, r, j + 1) for k in KEYS for r in (1, 2, 3)}
        for j in range(3)
    )
    host = read(REP / "session.json")["endpoint"]
    trials = []
    traces = []
    quality = []
    identical = []
    cases = [e for e in data.cases if e["parent"] == pid and e["spp"] == 8]
    assert len(cases) == 3
    refs = data.targets(cases[0])
    anchors = {e["repeat"]: data.load(e)["beauty"] for e in cases}
    seen = {}
    tol = spec["config"]["tolerances"]
    common = dict(parent=pid, family=cases[0]["family"], split=split, host=host, block=key)
    for order, row in enumerate(d["records"]):
        k, r, rep = row["key"], row["render_repeat"], row["rep"]
        method = spec["methods"][k]
        draws = spec["seeds"][pid][str(method["spp"]) + "-" + str(r)][method["mode"]]
        meta = dict(
            **common,
            key=k,
            repeat=r,
            spp=method["spp"],
            mode=method["mode"],
            seeds=" ".join(map(str, draws)),
        )
        assert row["calls"] == len(row["trace"]) == method["step"] and row["order"] == order
        assert (
            row["render_calls"] == len(draws) and row["render_batch"] * len(draws) == method["spp"]
        )
        assert (row["guide_sha256"] is not None) == method["guides"]
        assert abs(sum(row[t] for t in COMPONENTS) - row["total_s"]) <= 1e-10
        assert (
            min(row[t] for t in COMPONENTS) > -1e-6
            and row["render_s"] > 0
            and row["total_s"] >= row["render_s"]
        )
        assert (
            row["first_repeat_rms"] <= tol["repeat_rms"]
            and row["z_repeat_rms"] <= tol["repeat_rms"]
        )
        if method["rho"] is not None:
            assert abs(row["w_mean"] - method["rho"]) <= tol["weight_mean_abs"]
        if rep == 1:
            seen[k, r] = row
            z = images[row["prediction_sha256"]]
            y = images[row["input_sha256"]]
            if k == RAW:
                assert np.array_equal(z, y)
            for ref, t in refs.items():
                quality.append(
                    dict(
                        **meta,
                        reference=ref,
                        rgb_rmse=rms(z, t),
                        raw_rmse=rms(y, t),
                        input_sha256=digest(y),
                        prediction_sha256=digest(z),
                        target_sha256=digest(t),
                        path=file.as_posix(),
                    )
                )
        assert all(
            row[f] == seen[k, r][f]
            for f in ("input_sha256", "w_sha256", "c_sha256", "guide_sha256")
        )
        trials.append(
            dict(
                **meta,
                non_render_s=row["total_s"] - row["render_s"],
                **{k: v for k, v in row.items() if k not in ("key", "render_repeat", "trace")},
            )
        )
        for tr in row["trace"]:
            traces.append(dict(**meta, rep=rep, **tr))
    for r in (1, 2, 3):
        f, s = seen[WEIGHTED, r], seen[SCALAR, r]
        assert f["input_sha256"] == s["input_sha256"] and f["c_sha256"] == s["c_sha256"]
        diff = rms(images[f["first_sha256"]], images[s["first_sha256"]])
        assert diff <= tol["first_rms"]
        yy = images[f["input_sha256"]]
        for ref, t in refs.items():
            direct = images[f["first_sha256"]]
            native = images[seen[ONCE, r]["prediction_sha256"]]
            q = rms(direct, t)
            identical.append(
                dict(
                    **common,
                    repeat=r,
                    reference=ref,
                    pair_input=digest(yy),
                    raw_stack_vs_e05_rms=rms(yy, anchors[r]),
                    same_e05=bool(np.array_equal(yy, anchors[r])),
                    first_rms=diff,
                    first_rgb_rmse=q,
                    scalar_minus_first=rms(images[s["prediction_sha256"]], t) - q,
                    weighted_minus_first=rms(images[f["prediction_sha256"]], t) - q,
                    native_direct_rgb_rmse=rms(native, t),
                    same_native_input=digest(yy) == seen[ONCE, r]["input_sha256"],
                )
            )
    return (
        trials,
        traces,
        quality,
        identical,
        [dict(**common, **z) for z in d["warmups"]],
        d["duration_s"],
    )


def budget(method, anchor):
    """Compare time and error to the anchor and flag a miss on either constraint."""
    dt = method["total_s"] - anchor["total_s"]
    de = method["rgb_rmse"] - anchor["rgb_rmse"]
    return dict(
        delta_total_s=dt,
        delta_render_s=method["render_s"] - anchor["render_s"],
        delta_non_render_s=method["non_render_s"] - anchor["non_render_s"],
        delta_rgb_rmse=de,
        overrun_s=max(dt, 0),
        overrun_pct=max(dt, 0) * 100 / anchor["total_s"],
        time_miss=int(dt > 0),
        error_miss=int(de > 0),
        # Matching the anchor requires satisfying both limits on the same comparison.
        joint_miss=int(dt > 0 or de > 0),
    )


def summarize(trials, quality):
    """Combine repeated trials and quality scores into scene-level timing comparisons."""
    parents = sorted({r["parent"] for r in trials})
    ix = {(v["parent"], v["key"], v["repeat"], v["reference"]): v["rgb_rmse"] for v in quality}
    seed = []
    scenes = []
    anchors = []
    drift = []
    for p in parents:
        for k in KEYS:
            vv = [v for v in trials if v["parent"] == p and v["key"] == k]
            assert len(vv) == 9
            meta = dict(parent=p, key=k, family=vv[0]["family"])
            seeds = []
            for r in (1, 2, 3):
                ts = sorted((v for v in vv if v["repeat"] == r), key=lambda v: v["rep"])
                assert [q["rep"] for q in ts] == [1, 2, 3]
                obs = dict(**meta, repeat=r, **{f: median([q[f] for q in ts]) for f in TIMES})
                seeds.append(obs)
                for ref in REFS:
                    seed.append(dict(**obs, reference=ref, rgb_rmse=ix[p, k, r, ref]))
                if k == RAW:
                    anchors.append(
                        dict(
                            **obs,
                            **{f"{f}_rep{q['rep']}": q[f] for f in MEASURED[:3] for q in ts},
                            change_s=ts[2]["total_s"] - ts[0]["total_s"],
                            render_change_s=ts[2]["render_s"] - ts[0]["render_s"],
                            **{f"order_rep{q['rep']}": q["order"] for q in ts},
                        )
                    )
            for ref in REFS:
                v = dict(
                    **meta,
                    reference=ref,
                    rgb_rmse=float(np.mean([ix[p, k, r, ref] for r in (1, 2, 3)])),
                    **{f: median([z[f] for z in seeds]) for f in TIMES},
                )
                scenes.append(v)
            rep = {
                (f, j): median([q[f] for q in vv if q["rep"] == j])
                for f in MEASURED[:3]
                for j in (1, 2, 3)
            }
            drift.append(
                dict(
                    **meta,
                    **{f"{f}_rep{j}": v for (f, j), v in rep.items()},
                    **{f"drift_{f}": rep[f, 3] - rep[f, 1] for f in MEASURED[:3]},
                )
            )
    scene = {(v["parent"], v["key"], v["reference"]): v for v in scenes}
    for v in scenes:
        raw = scene[v["parent"], RAW, v["reference"]]
        v.update(raw_total_s=raw["total_s"], raw_rgb_rmse=raw["rgb_rmse"], **budget(v, raw))
    summary = []
    paired = []
    for ref in REFS:
        for k in KEYS:
            same = [scene[p, k, ref] for p in parents]
            points = [v for v in drift if v["key"] == k]
            summary.append(
                dict(
                    key=k,
                    reference=ref,
                    n=len(parents),
                    **{
                        f: float(np.mean([v[f] for v in same]))
                        for f in (*TIMES, "rgb_rmse", "delta_total_s", "delta_rgb_rmse")
                    },
                    **{
                        f: sum(v[f] for v in same)
                        for f in ("time_miss", "error_miss", "joint_miss")
                    },
                    **{
                        f: float(np.mean([v[f] for v in points]))
                        for f in points[0]
                        if "_rep" in f or f.startswith("drift_")
                    },
                )
            )
        for k, base in [(k, RAW) for k in KEYS[1:]] + [
            (WEIGHTED, SCALAR),
            (WEIGHTED, ONCE),
            (WEIGHTED, OIDN),
            (WEIGHTED, OPTIX),
            (OPTIX, OIDN),
        ]:
            for metric in MEASURED:
                left, right = [[scene[p, j, ref][metric] for p in parents] for j in (k, base)]
                paired.append(
                    dict(
                        key=k,
                        baseline=base,
                        metric=metric,
                        reference=ref,
                        **effect(left, right, parents),
                    )
                )
    return dict(
        seed=seed, scenes=scenes, anchors=anchors, drift=drift, summary=summary, paired=paired
    )


def verify(split):
    """Validate the expected pilot or held-out scene count and replay records."""
    data = Reader(split)
    out = REP / split
    spec = read(out / "design.json")
    start = time.monotonic()
    parent_n = len(spec["blocks"])
    assert parent_n == (10 if split == TEST else 1)
    values = [check_block(data, b, spec) for b in spec["blocks"]]
    tables = {
        name: [x for a in values for x in a[i]]
        for i, name in enumerate(("timings", "traces", "native", "identical", "warmups"))
    }
    assert len(tables["timings"]) == 54 * parent_n and len(tables["traces"]) == 171 * parent_n
    assert len(tables["native"]) == 54 * parent_n and len(tables["identical"]) == 9 * parent_n
    assert len({r["host"] for r in tables["timings"]}) == 1
    tables.update(summarize(tables["timings"], tables["native"]))
    for name, records in tables.items():
        table(out / "timing" / (name + ".csv"), records)
    results = dict(
        lock=data.lock,
        split=split,
        parents=parent_n,
        timed_runs=len(tables["timings"]),
        settings=len(KEYS),
        warmups=len(tables["warmups"]),
        predictions=18 * parent_n,
        calls=len(tables["traces"]),
        identical_input=3 * parent_n,
        exact_e05=sum(v["same_e05"] for v in tables["identical"] if v["reference"] == "mean"),
        max_stack_rms=max(v["raw_stack_vs_e05_rms"] for v in tables["identical"]),
        max_repeat_rms=max(v["z_repeat_rms"] for v in tables["timings"]),
        measured_block_seconds=sum(a[-1] for a in values),
        verification_seconds=time.monotonic() - start,
        host=read(REP / "session.json")["endpoint"],
        hashes=hashes([out / "timing" / (k + ".csv") for k in tables]),
    )
    verification = out / "timing" / "verification.json"
    if verification.exists():
        results["verification_seconds"] = read(verification)["verification_seconds"]
    write(verification, results)
    print(split, {k: v for k, v in results.items() if k != "hashes"}, state(), flush=True)
    return results


def forecast():
    """Estimate the full replay cost using measured audit work."""
    out = REP / AUDIT
    data = verify(AUDIT)
    assert data["max_stack_rms"] <= read(out / "design.json")["config"]["tolerances"]["guide_rms"]
    q = read(out / "exports/quality-000.json")
    path = ART / AUDIT / "exports/quality-000.npz"
    check(path, q["sha256"])
    index = read(out / "upload-index.json")["items"]
    prev = {
        v["case"]: v
        for v in rows(REP / "audit-parity-index.csv.gz")
        if v["method"].startswith("optix-")
    }
    errors = []
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["record"].tobytes())
        for i in range(20):
            item = index[i]
            h = prev[item["case"]]
            assert (
                item["sha256"] == meta["records"][i]["sha256"]
                and h["input_digest"] == item["inputs"]["beauty"]
            )
            with np.load(h["prediction"], allow_pickle=False) as y:
                a = y[h["array"]]
            assert digest(a) == h["prediction_sha256"]
            errors.append(rms(f[str(i)], a))
    assert max(errors) <= 1e-6
    session = read(REP / "session.json")
    assert session["hardware"] == "T4"
    seconds = data["measured_block_seconds"]
    send = read(REP / "uploads/pilot.json")["seconds"]
    download = q["download_s"] + sum(
        read(p)["download_s"] for p in (out / "exports").glob("block-*.json")
    )
    estimate = 10 * seconds + 15 * send + 16 * download + 600
    rate = float(re.search(r"(\d+(?:\.\d+)?)/hr", " ".join(session["rate"])).group(1))
    stats = dict(
        pilot_parent="media-haze",
        timed=54,
        audit_optix=20,
        max_prior_rms=max(errors),
        seconds=seconds,
        projected_gpu_s=estimate,
        rate=rate,
        estimated_units=rate * estimate / 3600,
        basis="Ten times volume pilot, 15 pilot uploads and 16 downloads plus ten minutes of coordination. Data transfer and validation overlap local inference.",
        projected_export_bytes=sum(read(p)["bytes"] for p in (out / "exports").glob("*.json")) * 22,
        **state(),
    )
    assert stats["free_bytes"] > stats["projected_export_bytes"] + 8e9
    write(out / "pilot-forecast.json", stats)
    print(stats)


def replay_go():
    """Check the locked run and pilot forecast before allowing held-out replay."""
    data = Reader(TEST)
    pilot = read(REP / AUDIT / "pilot-forecast.json")
    out = REP / TEST
    assert all((out / (k + "-complete.json")).exists() for k in ("core", "direct", "optix"))
    need = pilot["seconds"] * 10 + 300
    elapsed = state()
    allow = elapsed["remaining_work_s"] > need and elapsed["free_bytes"] > 8e9
    write(out / "replay-go.json", dict(allow=allow, lock=data.lock, projected_s=need, **elapsed))
    print("Replay readiness", allow, need, elapsed)


if __name__ == "__main__":
    if sys.argv[1] == "forecast":
        forecast()
    elif sys.argv[1] == "go":
        replay_go()
    else:
        verify(sys.argv[1])
