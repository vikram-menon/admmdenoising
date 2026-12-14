"""Gated, resumable historical and acquisition pilots. No audit quality scoring."""

import json
import time
from pathlib import Path
from time import perf_counter_ns as ns

import numpy as np

from admmdenoising.core.weights import penalty_map, sample_scores
from admmdenoising.paths import source_file

from .cpu_engine import (
    Machine,
    cpu_tick,
    cpu_usage,
    elapsed,
    memory,
    original,
    quiet,
    quiet_gate,
)
from .cpu_plan import (
    ART,
    DESIGN,
    FIXTURE,
    GUIDES,
    HIST_ROOT,
    ORIGINAL,
    OUT,
    PARENTS,
    TOL,
    C,
    canonical,
    clock_state,
    digest,
    filename,
    now,
    read_json,
    save_csv,
    sha256,
    verify_design,
    write_json,
)


def cpu_compat(b, pid, spp):
    """Use the predeclared tolerances on fresh draws, no pixel equality across hosts."""
    assert pid in C["historical"]
    folder = HIST_ROOT / pid

    def load(name):
        """Load historical RGB and guide channels in double precision."""
        with np.load(folder / name, allow_pickle=False) as f:
            return {k: f[k].astype(float) for k in ("beauty", *GUIDES)}

    noisy = [load(filename(spp, r)) for r in (1, 2, 3)]
    archive = {k: np.mean([x[k] for x in noisy], axis=0) for k in noisy[0]}
    ref = sum(load(filename(0, i))["beauty"] for i in (1, 2)) * 0.5
    thresholds = TOL["historical"]
    side = thresholds["tile_side"]

    def tiles(x):
        """Average fixed spatial tiles to reduce sensitivity to individual noisy rays."""
        return x.reshape(256 // side, side, 256 // side, side, 3).mean((1, 3), dtype=float)

    y = b["beauty"].astype(float)
    assert all(np.isfinite(b[k]).all() and b[k].shape == archive[k].shape for k in archive)
    rms = original.rms
    archival = [rms(a["beauty"] - ref) for a in noisy]
    ratio = rms(y - ref) / np.median(archival)
    vals = dict(
        guide_normal_rms=rms(b["normal"] - archive["normal"]),
        guide_albedo_rms=rms(b["albedo"] - archive["albedo"]),
        depth_relative_rms=rms(b["depth"] - archive["depth"]) / rms(archive["depth"]),
        mask_disagreement=float(np.mean((b["depth"] > 0) != (archive["depth"] > 0))),
        mean_rgb_relative=float(np.max(np.abs(y.mean((0, 1)) / ref.mean((0, 1)) - 1))),
        mean_tile_normalized_rms=rms(tiles(y) - tiles(ref)) / rms(tiles(ref)),
    )
    valid = {k: bool(v <= thresholds[k]) for k, v in vals.items()}
    low, high = thresholds["relative_rmse_range"]
    valid.update(rmse_ratio=bool(low <= ratio <= high))
    return dict(
        **vals,
        ratio=float(ratio),
        historical_rmse=archival,
        cpu_rmse=rms(y - ref),
        cpu_mean=y.mean((0, 1)).tolist(),
        reference_mean=ref.mean((0, 1)).tolist(),
        valid=valid,
        passed=all(valid.values()),
    )


def seeds(spec, pid, stage, m):
    """Look up the seed list shared by methods at the same acquisition setting."""
    return spec["draws"][f"{pid}/{stage}/{m['spp']}/{m['mode']}"]


def acquisition(engine, sc, spec, pid, spp):
    """Check fresh acquisition paths and their timing against the raw render control."""
    native = spec["methods"][f"raw@{spp}"]
    stack = spec["methods"][f"frozen/k2/firefly@{spp}"]
    nseeds = seeds(spec, pid, "pilot", native)
    draws = seeds(spec, pid, "pilot", stack)
    for m in (native, stack):
        engine.acquire(sc, m, seeds(spec, pid, "heat", m))
    a, b, c = [], [], []
    records = []
    rng = np.random.default_rng(C["seed"] + spp)
    for rep in range(1, 4):
        order = rng.permutation(["native", "extract", "stream"]).tolist()
        for mode in order:
            if mode == "native":
                start = ns()
                plain, _, t, _ = engine.acquire(sc, native, nseeds)
                a.append(elapsed(start))
                records.append(
                    dict(
                        path=mode,
                        rep=rep,
                        ordinal=order.index(mode),
                        total_s=a[-1],
                        render_s=t["render_s"],
                        copy_s=t["copy_s"],
                        stats_s=t["stats_s"],
                        maps_s=0.0,
                        weight_s=0.0,
                        calls=t["render_calls"],
                        batch=t["render_batch"],
                        **memory(),
                    )
                )
            elif mode == "extract":
                full, t = engine.acquire(sc, stack, draws, extract_only=True)
                b.append(t["total_s"])
                records.append(
                    dict(
                        path=mode,
                        rep=rep,
                        ordinal=order.index(mode),
                        total_s=b[-1],
                        render_s=t["render_s"],
                        copy_s=t["copy_s"],
                        stats_s=0.0,
                        maps_s=0.0,
                        weight_s=0.0,
                        calls=t["render_calls"],
                        batch=t["render_batch"],
                        **memory(),
                    )
                )
            else:
                start = ns()
                obs, maps, t, _ = engine.acquire(sc, stack, draws)
                cut = ns()
                w = penalty_map(maps["firefly"], stack["rho"], stack["alpha"])
                weight_s = elapsed(cut)
                c.append(elapsed(start))
                records.append(
                    dict(
                        path=mode,
                        rep=rep,
                        ordinal=order.index(mode),
                        total_s=c[-1],
                        render_s=t["render_s"],
                        copy_s=t["copy_s"],
                        stats_s=t["stats_s"],
                        maps_s=t["maps_s"],
                        weight_s=weight_s,
                        calls=t["render_calls"],
                        batch=t["render_batch"],
                        **memory(),
                    )
                )
        rays = np.stack(full)
        # Accumulate individual rays in double precision and round once, matching the observation
        # used in the timed path.
        assert np.array_equal(rays.mean(axis=0, dtype=float).astype("f"), obs["beauty"])
        # Independently reduce the retained rays using the archived E05 definition.
        blank = np.zeros_like(rays[0])
        baseline = sample_scores(rays, blank, blank[..., 0], blank, 0.01)["firefly"]
        diff = float(np.max(np.abs(maps["firefly"] - baseline)))
        diff_w = float(np.max(np.abs(w - penalty_map(baseline, stack["rho"], stack["alpha"]))))
        assert max(diff, diff_w) < TOL["map_max"] and w.min() > 0
        for entry in records[-3:]:
            entry.update(
                mean_sha256=digest(plain["beauty"] if entry["path"] == "native" else obs["beauty"]),
                map_error=diff,
                w_error=diff_w,
            )

    def mid(v):
        """Report the median across pilot repetitions."""
        return float(np.median(v))

    return dict(
        native_s=mid(a),
        extract_s=mid(b),
        stream_s=mid(c),
        extra_extract_s=mid(b) - mid(a),
        extra_stream_s=mid(c) - mid(b),
        stats_s=mid([v["stats_s"] for v in records if v["path"] == "stream"]),
        map_and_w_s=mid([v["maps_s"] + v["weight_s"] for v in records if v["path"] == "stream"]),
        records=records,
    )


def methods_check(engine, spec):
    """Validate deterministic replays and the original method fixture."""
    result = {}
    with np.load(FIXTURE, allow_pickle=False) as f:
        for key in ("frozen", "oidn", "rgb"):
            m = spec["methods"][f"{key}/single@8"]
            data = {k: f[k] for k in (("beauty", *GUIDES) if m["guides"] else ("beauty",))}
            z = engine.infer(data, {}, m)[0]
            again = engine.infer(data, {}, m)[0]
            repeat = original.rms(z.astype(float) - again)
            assert repeat <= TOL["repeat_rms"]
            r = dict(
                input=digest(data["beauty"]),
                cpu=digest(z),
                repeat_rms=repeat,
                binding=list(data),
                finite=bool(np.isfinite(z).all()),
            )
            assert r["finite"]
            if key != "rgb":
                expected = f["expected_" + key]
                assert digest(expected) == read_json(ORIGINAL / "fixture.json")["predictions"][key]
                r["expected"] = digest(expected)
                r["direct_rms"] = original.rms(z.astype(float) - expected)
                assert r["direct_rms"] <= TOL["direct_rms"][key]
            result[key] = r
    return result


def historical(engine, spec, pid):
    """Check one historical scene for CPU compatibility and record the evidence."""
    scenes, load = engine.scenes(pid)
    record = dict(scene_init_s=load, checks={}, acquisition={}, warmups=[], first=[], utc=now())
    for s in (8, 32):
        m = spec["methods"][f"frozen/k2/firefly@{s}"]
        # AOV path for geometry checks only, FFDNet's deployment paths never require guides.
        d = seeds(spec, pid, "pilot", m)
        engine.acquire(scenes[True], m, seeds(spec, pid, "heat", m))
        obs, maps, _, _ = engine.acquire(scenes[True], m, d)
        report = cpu_compat(obs, pid, s)
        path = ART / "historical" / f"{pid}-{s}.npz"
        path.parent.mkdir(exist_ok=True)
        with path.with_suffix(".pending").open("wb") as f:
            np.savez(f, **obs)
        path.with_suffix(".pending").replace(path)
        report["file"] = path.as_posix()
        report["sha256"] = sha256(path)
        record["checks"][str(s)] = report
        print(
            "Historical", pid, s, "passed", report["passed"], "ratio", report["ratio"], flush=True
        )
        if not report["passed"]:
            write_json(ART / f"compatibility-failure-{time.time_ns()}.json", record)
            raise ValueError(report)
        record["acquisition"][str(s)] = acquisition(engine, scenes[False], spec, pid, s)
        # Compare actual first calls to a direct evaluation on the same draw.
        direct = spec["methods"][f"frozen/single@{s}"]
        control = engine.infer({"beauty": obs["beauty"]}, {}, direct)[0]
        for key in (f"frozen/k2/scalar@{s}", f"frozen/k2/firefly@{s}"):
            z, h, _, w, _, _ = engine.infer(obs, maps, spec["methods"][key])
            err = original.rms(h[0][4].astype(float) - control)
            assert (
                err <= TOL["first_rms"]
                and len(h) == 2
                and abs(w.mean(dtype=float) - 0.75) < TOL["mean_w"]
            )
            record["first"].append(dict(key=key, rms=err))
    return record


def price(engine, spec, pid):
    """Measure warmed pilot costs under the prescribed method ordering."""
    scenes, load = engine.scenes(pid)
    heavy = pid in C["pilot_cost"]
    keys = ["raw@8", "raw@32", "oidn/single@8", "frozen/k2/scalar@8"]
    if heavy:
        keys += [
            "raw@128",
            "frozen/single@8",
            "rgb/single@8",
            "oidn/single@32",
            "frozen/k2/scalar@32",
            "frozen/k2/firefly@32",
            "frozen/k8/scalar@32",
            "frozen/k8/firefly@32",
        ]
    result = dict(scene_init_s=load, warmups={}, timed={}, utc=now(), acquisition={})
    seq = np.random.default_rng(C["seed"]).permutation(keys).tolist()
    for mode in ("heat", "pilot"):
        for key in keys if mode == "heat" else seq:
            m = spec["methods"][key]
            tick = ns()
            info, arrays, _ = engine.measure(scenes[m["guides"]], m, seeds(spec, pid, mode, m))
            result["warmups" if mode == "heat" else "timed"][key] = dict(
                info, wall_s=elapsed(tick), **memory()
            )
    if heavy:
        k2 = result["timed"]
        for a in ("scalar", "firefly"):
            assert (
                k2[f"frozen/k2/{a}@32"]["input_sha256"] == k2[f"frozen/k8/{a}@32"]["input_sha256"]
            )
            assert (
                k2[f"frozen/k2/{a}@32"]["first_sha256"] == k2[f"frozen/k8/{a}@32"]["first_sha256"]
            )
        assert (
            k2["frozen/k2/scalar@32"]["first_sha256"] == k2["frozen/k2/firefly@32"]["first_sha256"]
        )
    if pid == "complex-abeautifulgame":
        for s in (8, 32):
            result["acquisition"][str(s)] = acquisition(engine, scenes[False], spec, pid, s)
    return result


def run():
    """Complete compatibility and acquisition checks before fixing a workload."""
    spec = verify_design()
    assert not (OUT / "execution-plan.json").exists()
    sources = {k: sha256(source_file(f"e07cpu_{k}.py")) for k in ("engine", "plan", "pilot")}
    folder = ART / "pilot" / canonical(sources)[:12]
    folder.mkdir(exist_ok=True, parents=True)
    quiet_gate("before pilot", 6)
    machine = Machine()
    hw = machine.hardware()
    write_json(OUT / "hardware.json", hw)
    print(
        "CPU checked", hw["cpu"], hw["variant"], hw["torch_device"], hw["oidn_threads"], flush=True
    )
    result = dict(historical={}, parents={}, sources=sources, design=sha256(DESIGN), utc=now())
    result["adapter"] = methods_check(machine, spec)
    all_acq = []
    for pid in [
        *C["historical"],
        *C["pilot_cost"],
        *[p for p in PARENTS if p not in C["pilot_cost"]],
    ]:
        hist = pid in C["historical"]
        path = folder / (pid + ".json")
        if not path.exists():
            for attempt in range(4):
                before = quiet_gate("pilot " + pid)
                if clock_state()["stop_measurements_remaining_s"] < 180:
                    raise TimeoutError("Insufficient time for additional pilots")
                print("Pilot", pid, now(), flush=True)
                write_json(ART / "pilot-progress.json", dict(pid=pid, utc=now(), attempt=attempt))
                tick = cpu_tick()
                rec = (historical if hist else price)(machine, spec, pid)
                usage = cpu_usage(tick)
                rec.update(before=before, usage=usage, clock=clock_state(), after=quiet(2))
                if usage["external_cores"] > 2 or not rec["after"]["clear"]:
                    write_json(folder / f"interference-{pid}-{time.time_ns()}.json", rec)
                    continue
                write_json(path, rec)
                break
        rec = read_json(path)
        result["historical" if hist else "parents"][pid] = rec
        for s, v in rec["acquisition"].items():
            all_acq.extend(dict(parent=pid, spp=s, **x) for x in v["records"])
        print(
            "Verified pilot",
            pid,
            round(rec["usage"]["wall_s"], 2),
            "s",
            rec["usage"]["external_cores"],
            flush=True,
        )
    machine.close()
    result.update(
        compatible=all(
            row["passed"] for r in result["historical"].values() for row in r["checks"].values()
        ),
        finished=clock_state(),
    )
    assert result["compatible"] and len(all_acq) == 54 and len(result["parents"]) == 10
    save_csv(OUT / "acquisition.csv", all_acq)
    write_json(OUT / "pilot.json", result)
    print("All historical and cost pilots passed", now(), flush=True)


if __name__ == "__main__":
    run()
