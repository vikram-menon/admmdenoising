"""Independent checks from saved arrays, ledgers and the execution lock. CPU only."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, median

import numpy as np

from admmdenoising.core.experiment_data import read_table
from admmdenoising.paths import source_file

from .cpu_forecast import locked
from .cpu_plan import (
    ART,
    DESIGN,
    HIST_ROOT,
    OUT,
    PARENTS,
    PLAN,
    ROOT,
    RUN,
    C,
    clock_state,
    read_json,
    require,
    sha256,
    verify_design,
    write_json,
)

TARGETS = ("mean", "A", "B")
SCORES = (
    "rgb_rmse",
    "q",
    "dim_rmse",
    "highlight_rmse",
    "dim_bias",
    "highlight_bias",
    "raw_rgb_rmse",
)
COSTS = (
    "render_s",
    "copy_s",
    "stats_s",
    "maps_s",
    "weight_s",
    "setup_s",
    "denoiser_s",
    "solver_sync_s",
)
METRICS = (*SCORES[:4], "total_s", "inference_s")
ORDER = tuple(sorted(PARENTS))
TOL = 1e-7


def rows(name):
    """Load a named CSV from this run’s evidence directory."""
    return read_table(OUT / (name + ".csv"))


def same(a, b, atol=2.0e-11):
    """Compare recomputed numeric fields within absolute and relative tolerances."""
    if not math.isclose(float(a), float(b), abs_tol=atol, rel_tol=1.0e-10):
        raise AssertionError((a, b))


def yes(value):
    """Decode the CSV representation of a Boolean flag."""
    assert value in ("True", "False"), value
    return value == "True"


def image_hash(array):
    """Hash image bytes in row-major order for comparison with worker receipts."""
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def references(pid):
    """Rebuild target images and masks for eligible evaluation scenes."""
    assert pid in PARENTS and pid not in C["historical"]
    reference = []
    for i in (1, 2):
        p = ROOT / "audit-v2" / pid / f"reference-{i}.npz"
        require(p, read_json(RUN)["inputs"][p.as_posix()])
        with np.load(p, allow_pickle=False) as f:
            reference.append(f["beauty"].astype("d"))
    a, b = reference
    assert not np.array_equal(a, b)
    out = {}
    for ref, target in zip(TARGETS, ((a + b) / 2, a, b), strict=True):
        lum = linear_y(target)
        # Independently evaluate the p25 and p99 masks. Ties are included.
        q1, q2 = np.percentile(lum, [25.0, 99.0])
        out[ref] = target, lum <= q1, lum >= q2
    return out


def linear_y(x):
    """Independently convert linear RGB to luminance."""
    return np.einsum("ijk,k->ij", x, np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32))


def rmse(x):
    """Calculate RMS using a double-precision sum over all elements."""
    return float(np.sqrt((x * x).sum(dtype="d") / x.size))


def score(arr, y, z, target, record):
    """Recompute quality fields from the retained arrays and scoring masks."""
    t, d, h = target
    err = arr[z] - t
    gray = linear_y(err)
    raw = rmse(arr[y] - t)
    e = rmse(err)
    assert raw > 0
    metrics = (e, e / raw, rmse(gray[d]), rmse(gray[h]), np.mean(gray[d]), np.mean(gray[h]), raw)
    for k, v in zip(SCORES, metrics, strict=True):
        same(v, record[k])
    assert int(record["dim_n"]) == int(d.sum()) and int(record["highlight_n"]) == int(h.sum())
    assert not yes(record["zero_denominator"])


def time_key(row):
    """Distinguish timing repetitions within a method and seed block."""
    return row["block"], row["key"], int(row["rep"])


def case_key(row):
    """Identify a quality observation independently of timing repetitions."""
    return row["reference"], row["parent"], int(row["repeat"]), row.get("key", row.get("source"))


def clear_load(gate):
    """Require evidence of a quiet machine before the block started."""
    assert gate["clear"] and not gate["e09_pids"] and gate["processes"] >= 15
    assert gate["system_percent"] < 12.5 and gate["busiest_other_cores"] < 0.85


def activity(meta, rec, count):
    """Check clock boundaries and measured external CPU load."""
    clear_load(meta["precheck"])
    assert meta["begin"] == rec["started"] and meta["end"] == rec["ended"]
    assert meta["load"]["external_cores"] <= 1.65 and rec["load"] == meta["load"]
    assert all(x["wall_s"] <= 2 or x["external_cores"] <= 2 for x in meta["round_load"])
    order = meta["timings"]
    stamps = [datetime.fromisoformat(r["utc"]) for r in order] + [
        datetime.fromisoformat(meta["end"])
    ]
    assert order[0]["utc"] >= meta["begin"]
    for i, r in enumerate(order):
        # Cross-check the monotonic timers against Windows timestamps. Allow clock slewing.
        assert (stamps[i + 1] - stamps[i]).total_seconds() >= r["total_s"] - 0.05
    assert (
        sum(x["total_s"] for x in order + meta["warmups"] + meta["drift"]) <= meta["load"]["wall_s"]
    )
    for x in meta["retries"]:
        clear_load(x["cleared"])
        require(Path(x["path"]), x["sha256"])
        with np.load(x["path"], allow_pickle=False) as f:
            bad = json.loads(f["record"].tobytes())
        assert bad["load"] == x["load"] and (
            x["load"]["external_cores"] > 2 or "E09" in x["reason"]
        )
        new = [a for a in order if a["rep"] == x["rep"]][x["start"] : x["stop"]]
        assert new and len(new) == len(bad["timings"])
        for before, after in zip(bad["timings"], new, strict=True):
            assert before["utc"] <= x["utc"] <= x["cleared"]["utc"] <= after["utc"]
            assert all(
                before[k] == after[k] for k in ("key", "parent", "repeat", "rep", "order", "seeds")
            )
        count.update(retried_windows=1, quarantined_rows=len(new))
    for r in meta["drift"]:
        assert r["key"] == "raw@8" and r["calls"] == 0 and r["parent"] == "glossy-held"
        assert r["total_s"] > 0 and r["input_sha256"] == r["prediction_sha256"]
        same(sum(r[f] for f in COSTS), r["total_s"])


def records(h, plan):
    """Reconcile block archives, trial identities, retained pixels and method coverage."""
    design = verify_design()
    manifest = read_json(OUT / "coverage.json")
    assert h == manifest["execution_plan"]
    assert plan["draws"] == design["draws"]
    assert len(set(n for seq in plan["draws"].values() for n in seq)) == sum(
        map(len, plan["draws"].values())
    )
    assert datetime.fromisoformat(plan["utc"]) < datetime.fromisoformat(C["stop_measurements_utc"])
    methods = plan["methods"]
    assert all(design["methods"][k] == v for k, v in methods.items())
    timed = rows("timings")
    full = rows("per-case")
    once = rows("matched-first")
    first = {case_key(r): r for r in once}
    cases = {case_key(r): r for r in full}
    trials = {time_key(r): r for r in timed}
    # Dictionary construction silently replaces duplicate keys. Compare lengths before relying on
    # the indexes for coverage.
    assert (len(first), len(cases), len(trials)) == (len(once), len(full), len(timed))
    assert len(timed) == len(full)
    trace = rows("traces")
    trace_map = defaultdict(list)
    for row in trace:
        trace_map[time_key(row)].append(row)
    assert len(trace) == sum(int(r["calls"]) for r in timed)
    inference = rows("inference-only")
    assert {time_key(r) for r in inference} == {k for k, v in trials.items() if int(v["calls"])}
    for r in inference:
        for field in ("inference_s", *COSTS[2:]):
            same(r[field], trials[time_key(r)][field])
    verify_pilot_and_host(h, plan)
    count = Counter()
    duration = defaultdict(list)
    warm = set()
    loaded = None
    last = plan["utc"]
    for i, block in enumerate(plan["blocks"]):
        tag = block["id"]
        p = block["parent"]
        rn = block["repeat"]
        path = OUT / "receipts" / (tag + ".json")
        if not path.exists():
            continue
        rec = read_json(path)
        assert rec["id"] == tag and rec["lock"] == h and rec["started"] >= last
        last = rec["ended"]
        assert last < rec["utc"] <= C["stop_measurements_utc"]
        assert (ART / "exports" / (tag + ".npz")).as_posix() == rec["path"]
        path = Path(rec["path"])
        assert path.stat().st_size == rec["bytes"]
        require(path, rec["sha256"])
        require(Path(rec["score_file"]), rec["score_sha256"])
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive["record"].tobytes())
            arr = {x: archive[x] for x in archive.files if x != "record"}
        for code, image in arr.items():
            assert (
                image_hash(image) == code and image.dtype == np.float32 and np.isfinite(image).all()
            )
        assert len(arr) == rec["arrays"]
        activity(meta, rec, count)
        assert (
            meta["lock"] == h
            and meta["block"] == tag
            and meta["hardware"]["variant"] == "llvm_ad_rgb"
        )
        assert meta["hardware"]["torch_device"] == "cpu"
        keys = sorted(k for k, v in methods.items() if v["tier"] <= rec["level"])
        assert len(keys) * 3 == rec["timings"] == len(meta["timings"])
        for x in meta["traces"]:
            csv_trace = trace_map[tag, x["key"], x["rep"]][x["step"] - 1]
            assert all(csv_trace[k] == ("" if v is None else str(v)) for k, v in x.items())
        for m in meta["warmups"]:
            warm.add((p, m["key"], meta["engine_pid"]))
        assert all((p, k, meta["engine_pid"]) in warm for k in keys)
        groups = defaultdict(list)
        for j, raw in enumerate(meta["timings"]):
            rep, seq = divmod(j, len(keys))
            key = [k for k in design["blocks"][i]["rounds"][rep] if k in keys][seq]
            assert raw["key"] == key and raw["order"] == seq and raw["rep"] == rep + 1
            assert (raw["parent"], raw["repeat"], raw["block"]) == (p, rn, tag)
            record = trials[tag, key, rep + 1]
            for name, v in raw.items():
                assert record[name] == ("" if v is None else str(v)), (name, record[name], v)
            m = methods[key]
            assert (
                list(map(int, raw["seeds"].split()))
                == plan["draws"][f"{p}/{rn}/{m['spp']}/{m['mode']}"]
            )
            assert (
                raw["calls"] == m["step"] and raw["render_batch"] * raw["render_calls"] == m["spp"]
            )
            assert raw["render_batch"] == (m["spp"] if m["mode"] == "native" else 1)
            assert (
                raw["bytes_copied"] == 256**2 * (10 if m["guides"] else 3) * 4 * raw["render_calls"]
            )
            assert raw["total_s"] > 0 and min(raw[k] for k in COSTS) >= 0
            same(sum(raw[k] for k in COSTS), raw["total_s"])
            same(raw["total_s"] - raw["render_s"] - raw["copy_s"], raw["inference_s"])
            same(sum(raw[k] for k in COSTS[2:6]), raw["preprocess_s"])
            diag = trace_map[tag, key, rep + 1]
            assert [int(x["step"]) for x in diag] == list(range(1, m["step"] + 1))
            same(sum(float(x["denoiser_s"]) for x in diag), raw["denoiser_s"])
            for x in diag:
                assert all(
                    math.isfinite(float(x[f])) and float(x[f]) >= 0
                    for f in (
                        "primal_rms",
                        "x_change_rms",
                        "z_change_rms",
                        "u_change_rms",
                        "negative",
                    )
                )
                if m["step"] > 1:
                    assert math.isfinite(float(x["dual_rms"]))
            assert max(raw["repeat_rms"], raw["input_repeat_rms"], raw["first_repeat_rms"]) <= 1e-6
            groups[key].append(raw)
            duration[p, rn, key].append(raw)
        if p != loaded:
            refs = references(p)
            loaded = p
        for key, values in groups.items():
            row = values[0]
            m = methods[key]
            a, b, f, v, g = (
                row[k + "_sha256"] for k in ("input", "prediction", "first", "w", "guide")
            )
            assert arr[a].shape == arr[b].shape == arr[f].shape == (256, 256, 3)
            assert bool(g) == m["guides"]
            if g:
                assert arr[g].shape == (256, 256, 7)
            if m["step"] > 1:
                assert arr[v].shape == (256, 256) and arr[v].min() > 0
                same(np.mean(arr[v], dtype=float), m["rho"], 1e-6)
                if m["solver"] == "scalar":
                    assert np.all(arr[v] == m["rho"])
                else:
                    assert np.ptp(arr[v]) > 0
                    for e, s in zip(
                        values, groups[key.replace("/firefly", "/scalar")], strict=True
                    ):
                        assert all(
                            e[c] == s[c]
                            for c in (
                                "input_sha256",
                                "seeds",
                                "guide_sha256",
                                "calls",
                                "first_sha256",
                            )
                        )
                    count["paired_w"] += 1
                if m["step"] == 8 and m["mode"] == "stack":
                    assert (
                        row["second_sha256"]
                        == groups[key.replace("/k8/", "/k2/")][0]["prediction_sha256"]
                    )
                    count["prefix_pairs"] += 1
                if m["mode"] == "native":
                    direct = groups[m["model"] + "/single@" + str(m["spp"])][0]
                    if a == direct["input_sha256"]:
                        assert f == direct["prediction_sha256"]
                        count["direct_agreement"] += 1
            else:
                assert not v and f == b
                if not m["step"]:
                    assert a == b
            for v2 in values:
                if v2["prediction_sha256"] == b:
                    count["exact_predictions"] += 1
            for ref in TARGETS:
                entry = cases[ref, p, rn, key]
                assert (
                    entry["input_sha256"] == a
                    and entry["prediction_sha256"] == b
                    and entry["first_sha256"] == f
                )
                assert entry["archive_sha256"] == rec["sha256"] and entry["status"] == "verified"
                assert entry["prediction"] == rec["path"] and entry["split"] == "audit-v2"
                score(arr, a, b, refs[ref], entry)
                for name in (*COSTS, "total_s", "inference_s", "acquisition_s", "preprocess_s"):
                    same(median(x[name] for x in values), entry[name])
                count["fresh_scores"] += 1
                if m["step"] > 1:
                    single = first[ref, p, rn, key]
                    assert single["prediction_sha256"] == f and single["input_sha256"] == a
                    score(arr, a, f, refs[ref], single)
                    count["fresh_first_scores"] += 1
            count["predictions"] += 1
        count.update(
            blocks=1,
            arrays=len(arr),
            timed=len(meta["timings"]),
            traces=len(meta["traces"]),
            warmups=len(meta["warmups"]),
            drift=len(meta["drift"]),
        )
        if count["blocks"] % 5 == 0:
            print("Independent recheck", count["blocks"], count["fresh_scores"], flush=True)
    assert count["fresh_scores"] == len(full) == count["timed"] and count[
        "fresh_first_scores"
    ] == len(first)
    assert count["drift"] == len(rows("drift")) == 2 * count["blocks"]
    assert count["warmups"] == len(rows("warmups"))
    assert count["predictions"] * 3 == len(full)
    assert count["blocks"] == manifest["verified_seed_blocks"]
    assert count["traces"] == len(trace)
    aud = read_json(OUT / "load-audit.json")
    assert count["retried_windows"] == manifest["retried_windows"] == len(aud["windows"])
    assert (
        count["quarantined_rows"]
        + sum(r["partial_timing_rows"] for r in manifest["archived_attempts"])
        == manifest["discarded_timing_rows"]
    )
    assert count["timed"] + manifest["discarded_timing_rows"] == aud["all_attempted_timing_rows"]
    assert len(aud["pilot"]["rejected"]) == manifest["pilot_retries"]
    for x in aud["pilot"]["rejected"]:
        require(Path(x["path"]), x["sha256"])
        assert not x["after"]["clear"] or x["usage"]["external_cores"] > 2
    assert len(set(x["seed"] for x in rows("drift"))) == 1
    for role, category in (
        ("core", "core"),
        ("option", "optional"),
        ("control", "extra_native_scalars"),
    ):
        relevant = {k for k, v in methods.items() if v["role"] == role}
        n = sum(r["key"] in relevant for r in timed)
        assert n == manifest[category]["timed"]
    sizes = Counter(r["key"] for r in timed)
    complete = sorted(k for k, v in sizes.items() if v == 90)
    assert complete == manifest["complete"]
    assert len(set((p, r) for p, r, k in duration)) == count["blocks"]
    assert (manifest["status"] == "same-day complete") == all(
        sizes[k] == 90 for k, v in design["methods"].items() if v["tier"] <= 3
    )
    return dict(count), cases, first, duration, complete


def verify_pilot_and_host(h, plan):
    """Validate host identity and reproduce the pilot compatibility checks."""
    pilot = read_json(OUT / "pilot.json")
    hw = read_json(OUT / "hardware.json")
    assert hw["torch_device"] == "cpu" and hw["torch_dtype"] == "torch.float32"
    assert hw["variant"] == "llvm_ad_rgb" and hw["backend"] == "JitBackend.LLVM"
    assert hw["torch_threads"] == hw["drjit_threads"] == hw["oidn_threads"] == 8
    assert hw["oidn_version"] == 20303 and hw["torch_cuda_build"] is None
    assert pilot["compatible"] and len(pilot["parents"]) == 10
    for p in list(pilot["parents"].values()) + list(pilot["historical"].values()):
        clear_load(p["before"])
        clear_load(p["after"])
        assert p["usage"]["external_cores"] <= 2
    assert set(pilot["historical"]) == set(C["historical"])
    for pid, p in pilot["historical"].items():
        for s in (8, 32):
            checks = p["checks"][str(s)]
            require(Path(checks["file"]), checks["sha256"])
            assert checks["passed"] and all(checks["valid"].values())
            with np.load(checks["file"], allow_pickle=False) as f:
                cpu = {
                    name: f[name].astype("d") for name in ("beauty", "normal", "depth", "albedo")
                }
                y = cpu["beauty"]
            ab = []
            for i in (1, 2):
                with np.load(HIST_ROOT / pid / f"reference-{i}.npz", allow_pickle=False) as f:
                    ab.append(f["beauty"].astype("d"))
            target = (ab[0] + ab[1]) * 0.5
            errs = []
            legacy = defaultdict(list)
            for i in (1, 2, 3):
                with np.load(
                    HIST_ROOT / pid / f"input-{s:02d}spp-r{i}.npz", allow_pickle=False
                ) as f:
                    errs.append(rmse(f["beauty"] - target))
                    for name in ("normal", "depth", "albedo"):
                        legacy[name].append(f[name].astype("d"))
            same(rmse(y - target) / median(errs), checks["ratio"])
            assert 0.5 <= checks["ratio"] <= 2 and checks["mean_rgb_relative"] <= 0.05
            avg = {name: sum(values) / 3 for name, values in legacy.items()}

            def tile(a):
                """Rebuild spatial averages directly from image patches."""
                return np.asarray(
                    [
                        a[i : i + 16, j : j + 16].mean(axis=(0, 1))
                        for i in range(0, 256, 16)
                        for j in range(0, 256, 16)
                    ]
                )

            fields = dict(
                guide_normal_rms=rmse(cpu["normal"] - avg["normal"]),
                guide_albedo_rms=rmse(cpu["albedo"] - avg["albedo"]),
                depth_relative_rms=rmse(cpu["depth"] - avg["depth"]) / rmse(avg["depth"]),
                mask_disagreement=np.logical_xor(cpu["depth"] > 0, avg["depth"] > 0).mean(),
                mean_rgb_relative=np.max(abs(y.sum((0, 1)) / target.sum((0, 1)) - 1)),
                mean_tile_normalized_rms=rmse(tile(y) - tile(target)) / rmse(tile(target)),
            )
            for key, val in fields.items():
                same(val, checks[key])
                assert val <= plan["config"]["tolerances"]["historical"][key]
    acq = rows("acquisition")
    assert len(acq) == 54
    observed = {}
    for p, v in {**pilot["parents"], **pilot["historical"]}.items():
        for s, trial in v["acquisition"].items():
            for x in trial["records"]:
                observed[p, s, x["rep"], x["path"]] = x
            for i in (1, 2, 3):
                assert (
                    observed[p, s, i, "stream"]["mean_sha256"]
                    == observed[p, s, i, "extract"]["mean_sha256"]
                )
            for kind in ("native", "extract", "stream"):
                same(
                    trial[kind + "_s"],
                    median(observed[p, s, i, kind]["total_s"] for i in (1, 2, 3)),
                )
            same(trial["extra_extract_s"], trial["extract_s"] - trial["native_s"])
            same(trial["extra_stream_s"], trial["stream_s"] - trial["extract_s"])
    assert len(observed) == 54
    for r in acq:
        orig = observed.pop((r["parent"], r["spp"], int(r["rep"]), r["path"]))
        assert all(str(x) == r[k] for k, x in orig.items())
        assert int(r["calls"]) * int(r["batch"]) == int(r["spp"])
        assert float(r["map_error"]) <= 2e-6 and float(r["w_error"]) <= 2e-6
        assert float(r["total_s"]) >= float(r["render_s"]) + float(r["copy_s"])
    assert set(pilot["parents"]) == set(ORDER)
    for p in C["pilot_cost"]:
        assert {"raw@128", "oidn/single@8", "frozen/k2/firefly@32", "frozen/k8/firefly@32"} <= set(
            pilot["parents"][p]["timed"]
        )
    tests = read_json(OUT / "tests.json")
    assert tests["tests"] >= 15 and not (tests["errors"] or tests["failures"] or tests["skipped"])
    for path, code in tests["hashes"].items():
        require(Path(path), code)
    replay = read_json(OUT / "replay.json")
    assert replay["lock"] == h
    require(source_file("e07cpu_replay.py"), replay["source"])
    assert replay["finish"]["utc"] < C["stop_measurements_utc"]
    assert replay["exact"] == sum(x["prediction_exact"] for x in replay["observations"])
    assert all(
        r["prediction_rms"] <= 1e-6 and r["first_rms"] <= 1e-6 and r["max_trace_error"] <= 1e-6
        for r in replay["observations"]
    )


def check_aggregates(cases, complete):
    """Recompute scene and overall score reductions from accepted cases."""
    quality = rows("quality")
    summary = rows("summary")
    points = {(r["reference"], r["parent"], r["key"]): r for r in quality + summary}
    assert len(points) == len(quality) + len(summary) == len(complete) * 33
    for (ref, p, k), r in points.items():
        if p == "ALL":
            orig = [points[ref, i, k] for i in ORDER]
        else:
            orig = [cases[ref, p, i, k] for i in (1, 2, 3)]
        for measure in (*SCORES, "total_s", "inference_s", "preprocess_s", "acquisition_s", *COSTS):
            vals = [float(v[measure]) for v in orig]
            stat = fmean if p == "ALL" or measure in SCORES else median
            same(r[measure], stat(vals))
            if p == "ALL":
                same(r[measure + "_median"], median(vals))
                if measure in METRICS:
                    low, high = interval(np.asarray(vals))
                    same(low, r[measure + "_lo"])
                    same(high, r[measure + "_hi"])
    return points


# Reconstruct bootstrap replicate weights independently. One column per parent.
indices = np.random.Generator(np.random.PCG64(74007)).choice(10, (10000, 10), replace=True)
weights = np.column_stack([(indices == j).sum(1) for j in range(10)]) / 10.0


def interval(x):
    """Take paired percentile limits using independently reconstructed scene weights."""
    return np.quantile(weights @ x, [0.025, 0.975])


def check_paired(r, x, y, prefix=""):
    """Check paired means, differences, interval limits and direction counts."""
    x = np.asarray(x)
    y = np.asarray(y)
    delta = x - y
    low, high = interval(delta)
    for k, v in dict(
        candidate_mean=x.mean(),
        baseline_mean=y.mean(),
        delta=delta.mean(),
        lo=low,
        hi=high,
        wins=sum(delta < -TOL),
        ties=sum(abs(delta) <= TOL),
        losses=sum(delta > TOL),
        worst_delta=delta.max(),
    ).items():
        same(r[prefix + k], v)
    if min(y) > 0:
        same(r[prefix + "gain_pct"], 100 * (1 - x.mean() / y.mean()))
        l, u = np.quantile(100 * (1 - (weights @ x) / (weights @ y)), (0.025, 0.975))
        same(r[prefix + "gain_lo"], l, 2e-7)
        same(r[prefix + "gain_hi"], u, 2e-7)
    assert (
        r[prefix + "worst_parent"] == ORDER[int(np.argmax(delta))]
        or abs(delta[ORDER.index(r[prefix + "worst_parent"])] - delta.max()) < 1e-12
    )


def check_effects(cases, first):
    """Match the published contrast ledger to the original cases and first calls."""
    raw = rows("paired")
    assert len(raw) == len(
        {
            tuple(
                r[k] for k in ("reference", "parent", "repeat", "candidate", "baseline", "contrast")
            )
            for r in raw
        }
    )
    grouped = defaultdict(list)
    for r in raw:
        ref, p, i, a, b = (
            r["reference"],
            r["parent"],
            int(r["repeat"]),
            r["candidate"],
            r["baseline"],
        )
        x = cases[ref, p, i, a]
        y = first[ref, p, i, a] if b.endswith("#first") else cases[ref, p, i, b]
        assert y["spp"] == x["spp"] == r["spp"]
        assert (x["input_sha256"] == y["input_sha256"]) == yes(r["same_input"])
        if r["contrast"] in ("weight", "iteration"):
            assert yes(r["same_input"])
        for k in METRICS:
            if k not in y:
                continue
            same(r[k + "_delta"], float(x[k]) - float(y[k]))
        grouped[ref, r["contrast"], a, b, p].append((x, y))
    fx = rows("effects")
    for r in fx:
        k = r["metric"]
        a, b = r["candidate"], r["baseline"]
        levels = [r["spp"]] if r["spp"] != "both" else ["8", "32"]
        ax, by = [], []
        for p in ORDER:
            vals = []
            for level in levels:
                if r["spp"] == "both":
                    ka = a + "@" + level
                    kb = ka + "#first" if b.endswith("#first") else b + "@" + level
                else:
                    ka, kb = a, b
                tuples = grouped[r["reference"], r["contrast"], ka, kb, p]
                assert len(tuples) == 3
                fn = median if k.endswith("_s") else fmean
                vals.append([fn(float(pair[j][k]) for pair in tuples) for j in (0, 1)])
            ax.append(fmean(x[0] for x in vals))
            by.append(fmean(x[1] for x in vals))
        check_paired(r, ax, by)
        assert int(r["observations"]) == 30 * len(levels)
    for r in rows("reference-sensitivity"):
        v = [float(r[k]) for k in TARGETS]
        assert yes(r["reversal"]) == (min(v) < -TOL and max(v) > TOL)
    return dict(contrasts=len(grouped) // 30, rows=len(raw), intervals=len(fx))


def check_frontiers(points, complete):
    """Rebuild efficient sets and budget comparisons from observed time and error."""
    groups = defaultdict(list)
    for (ref, p, k), x in points.items():
        groups[ref, p].append(x)
    for r in rows("frontier"):
        pt = groups[r["reference"], r["parent"]]
        tx, ey = float(r["total_s"]), float(r["rgb_rmse"])
        among = [v for v in pt if float(v["total_s"]) <= tx and float(v["rgb_rmse"]) <= ey]
        assert yes(r["on_frontier"]) == all(
            (float(v["total_s"]), float(v["rgb_rmse"])) == (tx, ey) for v in among
        )
    eq = rows("equivalent-spp")
    for r in eq:
        key = (r["reference"], r["parent"])
        x = points[*key, r["candidate"]]
        ts = float(x["total_s"])
        options = [y for y in groups[key] if y["key"] != x["key"]]
        if r["pool"] == "raw":
            options = [v for v in options if v["key"].startswith("raw@")]
        elif r["pool"] == "oidn":
            options = [v for v in options if v["key"].startswith(("oidn/single@", "rgb/single@"))]
        q = [v for v in options if float(v["rgb_rmse"]) <= float(x["rgb_rmse"])]
        assert len(options) == int(r["tested"]) and len(q) == int(r["reached"])
        assert yes(r["unreachable"]) == (not q)
        if q:
            assert min(int(v["spp"]) for v in q) == int(r["lowest_spp"])
            assert (
                min(q, key=lambda v: (int(v["spp"]), float(v["total_s"]), v["key"]))["key"]
                == r["lowest_key"]
            )
            assert (
                min(q, key=lambda v: (float(v["total_s"]), int(v["spp"]), v["key"]))["key"]
                == r["fastest_key"]
            )
            same(min(float(v["total_s"]) for v in q), r["fastest_s"])
            same(ts / float(r["fastest_s"]), r["qualifier_speedup_x"])
            assert all(r[k] in {v["key"] for v in q} for k in ("lowest_key", "fastest_key"))
        else:
            assert not r["qualifier_speedup_x"] and not r["fastest_key"]
    budgets = rows("budgets")
    by = defaultdict(list)
    for r in budgets:
        ref, p = r["reference"], r["parent"]
        a = points[ref, p, r["candidate"]]
        b = points[ref, p, r["anchor"]]
        dt = float(a["total_s"]) - float(b["total_s"])
        de = float(a["rgb_rmse"]) - float(b["rgb_rmse"])
        same(max(0.0, dt), r["overrun_s"])
        same(dt, r["delta_s"])
        for k in ("rgb_rmse", "dim_rmse", "highlight_rmse"):
            same(float(a[k]) - float(b[k]), r["delta_" + k])
            same(a[k], r["candidate_" + k])
            same(b[k], r["anchor_" + k])
        same(float(a["total_s"]) / float(b["total_s"]), r["utilization"])
        assert (dt <= 0) == yes(r["fits"])
        assert (dt <= 0 and de < -TOL) == yes(r["meets_both"])
        assert (de <= 0) == bool(r["speedup_if_quality_met"])
        if de <= 0:
            same(r["speedup_if_quality_met"], float(b["total_s"]) / float(a["total_s"]))
        if p != "ALL":
            by[ref, r["anchor"], r["candidate"]].append(r)
    for r in rows("budget-winners"):
        assert yes(r["available"]) == (r["anchor"] in complete)
        if yes(r["available"]):
            subset = [
                x
                for x in groups[r["reference"], r["parent"]]
                if float(x["total_s"]) <= float(r["budget_s"])
            ]
            assert len(subset) == int(r["feasible"])
            assert (
                min((float(x["rgb_rmse"]), float(x["total_s"]), x["key"]) for x in subset)[2]
                == r["best"]
            )
    summary = rows("budget-summary")
    for r in summary:
        ref, b, a = r["reference"], r["anchor"], r["candidate"]
        pts = by[ref, b, a]
        assert len(pts) == 10 and sum(not yes(v["fits"]) for v in pts) == int(r["overruns"])
        assert sum(yes(v["meets_both"]) for v in pts) == int(r["both_count"])
        assert {x["parent"] for x in pts if not yes(x["meets_both"])} == set(r["misses"].split())
        assert sum(x["lowest_error_fit"] == a for x in pts) == int(r["lowest_error_fit_count"])
        for k in ("rgb_rmse", "dim_rmse", "highlight_rmse", "total_s"):
            check_paired(
                r,
                [float(points[ref, p, a][k]) for p in ORDER],
                [float(points[ref, p, b][k]) for p in ORDER],
                k + "_",
            )
    assert len(budgets) == len(summary) * 11
    return dict(budgets=len(budgets), budget_intervals=len(summary) * 4, equivalents=len(eq))


def check_breaks(points, duration):
    """Verify the break-even sample calculation against recorded render durations."""
    breaks = rows("break-even")
    for r in breaks:
        p, k = r["parent"], r["key"]
        x = points["mean", p, k]
        s = int(x["spp"])
        low, high = (f"raw@{j}" for j in (s, s * 2))
        delta = float(x["total_s"]) - float(points["mean", p, r["direct"]]["total_s"])
        same(r["extra_s"], delta)
        if ("mean", p, high) not in points:
            assert r["flag"] == "missing raw interval"
            continue
        d = float(points["mean", p, high]["total_s"]) - float(points["mean", p, low]["total_s"])
        slope = d / s
        same(r["seconds_per_spp"], slope)
        if slope > 0:
            same(r["estimated_extra_spp"], delta * s / d, 1e-8)
        else:
            assert not r["estimated_extra_spp"]
        samples = [
            np.asarray([[v["total_s"] for v in duration[p, j, a]] for j in (1, 2, 3)])
            for a in (low, high)
        ]
        noise = sum(2 * median(abs(ts.ravel() - median(np.median(ts, axis=1)))) for ts in samples)
        unstable = (
            np.median(samples[1], axis=1) <= np.median(samples[0], axis=1)
        ).any() or d <= noise
        assert yes(r["stable"]) == (not unstable and delta > 0 and d > 0)
    return len(breaks)


def main():
    """Require agreement across the plan, pilot, replay and analysis before sign-off."""
    h, plan = locked()
    n, cases, first, duration, complete = records(h, plan)
    report = dict(lock=h, checked=n, complete=complete)
    if complete:
        data = check_aggregates(cases, complete)
        report.update(
            aggregates=len(data),
            effects=check_effects(cases, first),
            frontiers=check_frontiers(data, complete),
            break_even=check_breaks(data, duration),
        )
    replay = read_json(OUT / "replay.json")
    assert set(complete) <= {r["key"] for r in replay["observations"]}
    report.update(
        status="passed",
        replayed=len(replay["observations"]),
        exact_replays=replay["exact"],
        verification_source=sha256(Path(__file__)),
        at=clock_state(),
        verified_files={p.name: sha256(p) for p in sorted(OUT.glob("*.csv"))},
    )
    write_json(OUT / "verification.json", report)
    print({k: v for k, v in report.items() if k not in ("verified_files", "complete")})


if __name__ == "__main__":
    main()
