"""Local E05 development, selection and locked transfer. Never send inference to Colab."""

import csv
import platform
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from admmdenoising.core.experiment_data import cases
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import source_file
from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case, utc, write_case

from .data import (
    ART,
    INPUTS,
    REPORT,
    ROOT,
    canonical,
    check,
    filename,
    immutable,
    read_inputs,
    read_json,
    sha256,
    write_json,
)
from .design import AXES, CFG, boundaries, grid, select, transfer
from .device import backend
from .engine import predict
from .metrics import measure, observation, rms, save_csv
from .pilot import RETAINED, release_check

SMOKE = [("glossy-gallery", 8, 1), ("indirect-underpass", 32, 1)]


def entry(rec, s, r, db):
    """Build a case identity from the planned layout and the verified file index."""
    row = db[rec["id"]]
    return dict(
        run=CFG["id"],
        dataset="v2",
        split=rec["split"],
        family=rec["family"],
        parent=rec["id"],
        layout=rec["id"],
        resolution=256,
        spp=s,
        repeat=r,
        integrator=rec["integrator"],
        guides="albedo+sh_normal+depth",
        unresolved=row["unresolved"],
        case=f"{rec['id']}/{s:02d}spp-r{r}",
        input_sha256=row["files"][filename(s, r)],
        ref_a_sha256=row["files"][filename(0, 1)],
        ref_b_sha256=row["files"][filename(0, 2)],
        manifest_sha256=row["manifest_sha256"],
        reference_spp=row["reference_spp"],
    )


def numerical(trace):
    """Remove runtime fields before comparing deterministic replay traces."""
    return [{k: v for k, v in t.items() if not k.endswith("seconds")} for t in trace]


def replay(record, bundle, methods, models, oidn):
    """Recompute an observation and compare saved step diagnostics and scores."""
    rows = {r["method"]: r for r in record["results"]}
    count = 0
    for row, z, trace, _ in predict(bundle, methods, models, oidn):
        saved = rows[row["method"]]
        for key in ("prediction_sha256", "c_sha256", "w_sha256"):
            assert row[key] == saved[key], (row["method"], key)
        old = record["traces"][row["trajectory_id"]][: row["step"]]
        assert numerical(old) == numerical(trace)
        count += 1
    assert count == len(methods)
    return count


def process(folder, metadata, rec, db, methods, models, oidn, *, save, smoke=False):
    """Resume an accepted case or save a new prediction bundle and receipt."""
    if (folder / "receipt.json").exists():
        saved = read_case(folder, metadata)
        assert {m["method"] for m in methods} == {row["method"] for row in saved["results"]}
        return saved
    info = metadata["entry"]
    bundle, targets = read_inputs(rec, info["spp"], info["repeat"], db[rec["id"]])
    scores = dict(observation(bundle, targets)) if save else {}
    denom = {k: rms(bundle["beauty"] - t) for k, t in targets.items()}
    arrays = {}
    record = dict(results=[], traces={}, target_sha256={k: digest(t) for k, t in targets.items()})
    start = perf_counter()
    for row, z, trace, changed in predict(bundle, methods, models, oidn, prefix_check=smoke):
        tid = row["trajectory_id"]
        if len(trace) >= len(record["traces"].get(tid, [])):
            record["traces"][tid] = trace
        metrics = {}
        if save:
            key = row["prediction_sha256"][:24]
            if key in arrays:
                assert np.array_equal(z, arrays[key])
            arrays[key] = z
            row["array"] = key
        for ref, t in targets.items():
            if save:
                result, h = measure(scores[ref], z, changed)
                metrics[ref] = dict(**result, hdr=h)
            else:
                e = rms(z - t)
                metrics[ref] = dict(
                    rgb_rmse=e,
                    q=e / denom[ref] if denom[ref] else None,
                    raw_rgb_rmse=denom[ref],
                    zero_denominator=not denom[ref],
                )
        row["scores"] = metrics
        record["results"].append(row)
    assert len(record["results"]) == len(methods)
    record["wall_s"] = perf_counter() - start
    write_case(folder, record, arrays, metadata)
    return read_case(folder, metadata)


def verify_arrays(folder, record, rec, db):
    """Reopen the saved predictions and check scores against all three references."""
    info = record["metadata"]["entry"]
    bundle, targets = read_inputs(rec, info["spp"], info["repeat"], db[rec["id"]])
    with np.load(folder / "arrays.npz", allow_pickle=False) as data:
        for row in record["results"]:
            z = data[row["array"]]
            assert digest(z) == row["prediction_sha256"] and np.isfinite(z).all()
            for ref, t in targets.items():
                score = row["scores"][ref]
                raw = float(np.sqrt(np.mean((bundle["beauty"] - t) ** 2)))
                e = float(np.sqrt(np.mean((z - t) ** 2)))
                assert score["rgb_rmse"] == e and score["raw_rgb_rmse"] == raw
                assert score["q"] == e / raw if raw else score["q"] is None
    return len(record["results"]) * 3


def parity(methods, models, oidn):
    # A previously published development observation only, never v2 test.
    """Check shared pilot predictions and metrics against historical controls."""
    c = next(c for c in cases(ROOT.parent, "development") if c.key == "glossy-dev/08spp-r1")
    bundle = c.observation()
    bundle["valid"] = bundle["depth"] > 0
    t = c.reference().astype(float)
    measured = {
        m["method"]: rms(z - t) for m, z, _, _ in predict(bundle, methods["methods"], models, oidn)
    }
    aliases = methods["aliases"]
    results = []

    def compare(source, label, v):
        """Track the largest difference after translating the historical method alias."""
        name = aliases.get(label, label)
        diff = abs(measured[name] - float(v))
        results.append(
            dict(
                source=source,
                case=c.key,
                reference="A",
                method=name,
                reference_rmse=v,
                replay_rmse=measured[name],
                absolute_difference=diff,
            )
        )

    for ix in range(1, 5):
        e = f"E0{ix}"
        p = Path("report/followups") / e / f"e0{ix}-20261211-{'cpu' if ix == 1 else 'directml'}"
        if ix == 3:
            p /= "estimators"
        with (p / "per-case.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["case"] != c.key or row["reference"] != "A":
                    continue
                model = row["model"]
                method = row.get("method")
                if ix == 1 and model in CFG["models"]:
                    tag = "direct" if row["solver"] == "single" else row["solver"]
                    if model + "-" + row["conditioning"] + "-" + row["solver"] != method:
                        continue
                    expected = (
                        "guides"
                        if model == "oidn"
                        else "spatial"
                        if model == "1k-spatial"
                        else "uniform"
                    )
                    if row["conditioning"] == expected:
                        compare(e, "historical/" + model + "/" + tag, row["rgb_rmse"])
                    elif model.startswith("1k-"):
                        compare(e, model + "/cross-" + row["solver"], row["rgb_rmse"])
                if ix == 2 and (key := method + "-k" + row["step"]) in measured:
                    compare(e, key, row["rgb_rmse"])
                if ix == 3 and row["control"] in ("direct", "scalar", "firefly", "pooled-relative"):
                    tag = "e03/" + row["setting"] + "/" + row["control"]
                    if row["control"] == "pooled-relative" and model.startswith("1k-"):
                        tag = "e03/" + row["setting"] + "/winner"
                    if tag in aliases:
                        compare(e, tag, row["rgb_rmse"])
                if ix == 4 and method in (
                    "spatial-direct",
                    "oidn-direct",
                    "spatial-median-5x5-8",
                    "oidn-median-3x3-8",
                    "spatial-short-pooled-relative",
                    "spatial-eight-pooled-relative",
                ):
                    if "pooled" in method:
                        tag = "pool/fixed/k" + ("2" if "short" in method else "8") + "/pooled"
                    else:
                        tag = model + ("/cap" if "median" in method else "/direct")
                    compare(e, tag, row["rgb_rmse"])
    save_csv(REPORT / "historical-parity.csv", results)
    totals = Counter(r["source"] for r in results)
    peak = max(r["absolute_difference"] for r in results)
    print("Historical development controls", totals, peak, flush=True)
    assert len(totals) == 4 and peak < 1e-6
    return dict(counts=dict(totals), max_abs=peak)


def run_stage(stage, items, db, methods, context, *, save=False, lock=None, smoke=False):
    """Execute a fixed case schedule and gather verified completion receipts."""
    models, oidn, h = context
    entries = [entry(p, s, r, db) for p, s, r in items]
    assert all(e["split"] == "dev-v2" or (e["split"] == "audit-v2" and lock) for e in entries)
    schedule = dict(
        stage=stage,
        environment_sha256=h,
        entries=entries,
        methods=methods,
        lock_sha256=lock,
        observations=len(items),
        expected=len(methods) * len(items),
    )
    schedule_sha = immutable(REPORT / (stage + "-plan.json"), schedule)
    receipts = {}
    by_method = defaultdict(list)
    replays = checked = 0
    for i, ((rec, s, r), e) in enumerate(zip(items, entries, strict=True)):
        folder = ART / stage / e["case"]
        meta = dict(entry=e, schedule_sha256=schedule_sha, env=h)
        try:
            record = process(folder, meta, rec, db, methods, models, oidn, save=save, smoke=smoke)
        except Exception as exc:
            write_json(
                ART / "errors" / stage / e["case"] / "error.json",
                dict(utc=utc(), error=repr(exc), metadata=meta),
            )
            raise
        receipts[e["case"]] = sha256(folder / "receipt.json")
        if save and (smoke or i == 0):
            checked += verify_arrays(folder, record, rec, db)
        if smoke:
            replays += replay(
                record, read_inputs(rec, s, r, db[rec["id"]])[0], methods, models, oidn
            )
        if not save:
            for m in record["results"]:
                row = m["scores"]["mean"]
                by_method[m["method"]].append((row["q"], row["rgb_rmse"], m["denoiser_s"]))
        print(
            stage,
            i + 1,
            "/",
            len(items),
            e["case"],
            len(methods),
            round(record["wall_s"], 2),
            "s",
            flush=True,
        )
    stats = dict(
        expected=len(items) * len(methods),
        records=receipts,
        plan_sha256=schedule_sha,
        checked_scores=checked,
        replayed=replays,
    )
    immutable(REPORT / (stage + "-receipts.json"), stats)
    results = []
    if not save:
        for m in methods:
            values = by_method[m["method"]]
            assert len(values) == len(items)
            scores = [q for q, _, _ in values if q is not None]
            results.append(
                dict(
                    m,
                    method=m["trajectory_id"],
                    n=len(values),
                    expected=len(items),
                    n_q=len(scores),
                    mean_q=float(np.mean(scores)) if scores else None,
                    mean_rgb_rmse=float(np.mean([e for _, e, _ in values])),
                    mean_denoiser_seconds=float(np.mean([t for _, _, t in values])),
                )
            )
    return results


def start(phase):
    """Check the required pilot, development or lock evidence before each phase."""
    import scipy
    import torch

    assert __debug__
    assert phase in ("smoke", "development", "transfer")
    if phase == "development":
        # Only the signed pilot inventory can enter this pass. Remaining
        # splits can still be rendering on the user-retained remote pair.
        hold = read_json(REPORT / "pilot" / "retained.json")
        assert hold["endpoints"] == RETAINED and hold["exports_complete"] and not hold["rendering"]
    else:
        release_check()
    plan = read_json(REPORT / "split-seeds.json")
    assert (
        plan["config"] == CFG
        and sha256(REPORT / "split-seeds.json") == read_json(REPORT / "run.json")["plan_sha256"]
    )
    data = read_json(ROOT / "dataset.json")
    assert data["plan_sha256"] == canonical(plan)
    db = {r["id"]: r for r in data["layouts"]}
    if phase != "smoke":
        gate = read_json(REPORT / "pilot-decision.json")
        assert gate["scale"] and gate["plan"] == canonical(plan)
        assert gate["local_smoke"] == sha256(REPORT / "smoke-local.json")
        assert all(sha256(REPORT / "pilot" / k) == v for k, v in gate["evidence"].items())
        verified = {k: v for k, v in db.items() if v["split"] == "dev-v2"}
        assert len(verified) == 10 and gate["manifests"] == {
            k: v["manifest_sha256"] for k, v in verified.items()
        }
        pilot = immutable(
            REPORT / "development-dataset.json",
            dict(version="v2", plan_sha256=canonical(plan), layouts=list(verified.values())),
        )
        assert pilot == read_json(REPORT / "pilot" / "snapshot.json")["dataset_sha256"]
        if phase == "development":
            db = verified
        else:
            assert len(db) == 90
            assert read_json(REPORT / "dataset-audit.json")["dataset_sha256"] == sha256(
                ROOT / "dataset.json"
            )
    models, path, details, setup = backend(CFG)
    extra = [
        source_file(n + ".py")
        for n in (
            "e03_engine",
            "e03_maps",
            "e03_metrics",
            "e04_methods",
            "followup_e02",
            "followup_e02_select",
            "followup_e03",
            "followup_e01",
            "followup_e04",
            "weights",
            "ffdnet",
            "oidn",
        )
    ]
    files = [
        source_file(n + ".py")
        for n in (
            "followup_e05",
            "e05_design",
            "e05_engine",
            "e05_maps",
            "e05_metrics",
            "e05_device",
            "e05_data",
        )
    ] + extra
    files += [
        Path("configs/protocols") / name
        for name in [
            "pilot_checkpoints.json",
            "iteration_count.json",
            "sample_statistics.json",
            "input_preprocessing.json",
            "pooled_variance.json",
            "sample_estimators.json",
        ]
    ]
    record = dict(
        backend=details,
        run_sha256=sha256(REPORT / "run.json"),
        source={p.as_posix(): sha256(p) for p in files},
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        platform=platform.platform(),
        command="python -u -m admmdenoising.studies.pooled_variance.run "
        + ("smoke" if phase == "smoke" else "development"),
        precision="float32 inference and solver, float64 metrics, mean target before scoring",
        timing="Shared direct call charged once per trajectory, prefixes through K. Setup/warmup and measurements outside solver excluded. Statistics, weights, preprocessing and C itemized.",
        dataset_sha256=None if phase == "smoke" else pilot,
    )
    if phase != "smoke":
        record.update(
            decision=sha256(REPORT / "pilot-decision.json"),
            audit_command="python -u -m admmdenoising.studies.pooled_variance.run transfer",
        )
    h = immutable(
        REPORT / ("smoke-environment.json" if phase == "smoke" else "transfer-environment.json"),
        record,
    )
    print(details["gpu"], "DirectML", setup, flush=True)
    dev = [(p, s, r) for p in plan["parents"] if p["split"] == "dev-v2" for s, r in INPUTS]
    with OIDN(path, CFG["threads"]) as oidn:
        context = models, oidn, h
        if phase == "smoke":
            registry = transfer()
            subset = [i for i in dev if (i[0]["id"], *i[1:]) in SMOKE]
            assert len(subset) == 2
            for rec, _, _ in subset:
                assert check(ROOT / rec["split"] / rec["id"], rec, plan["code"]) == db[rec["id"]]
            run_stage(
                "smoke-local", subset, db, registry["methods"], context, save=True, smoke=True
            )
            result = parity(registry, models, oidn)
            immutable(
                REPORT / "smoke-local.json",
                dict(
                    historical=result,
                    receipts=sha256(REPORT / "smoke-local-receipts.json"),
                    environment=h,
                ),
            )
            return
        assert phase in ("transfer", "development") and len(dev) == 60
        tuning = run_stage("grid", dev, db, grid(), context)
        more, why = boundaries(tuning)
        immutable(REPORT / "boundary.json", dict(triggers=why, configs=more))
        if more:
            tuning.extend(run_stage("boundary", dev, db, more, context))
        choices, sensitivity = select(tuning)
        strengths = run_stage("strength", dev, db, sensitivity, context)
        save_csv(REPORT / "grid.csv", tuning + strengths)
        registry = transfer(choices, strengths)
        if shutil.disk_usage(".").free < 190 * len(registry["methods"]) * 256**2 * 12:
            raise RuntimeError("Not enough room for linear predictions")
        selection = dict(
            choices=choices,
            registry=registry,
            reference="mean",
            grid_sha256=sha256(REPORT / "grid.csv"),
        )
        selected = immutable(REPORT / "selection.json", selection)
        run_stage("development", dev, db, registry["methods"], context, save=True, lock=selected)
        decision = advance(registry, dev)
        lockpath = REPORT / "lock.json"
        lock = dict(
            selection=selected,
            decision=decision,
            environment=h,
            receipts={
                k: sha256(REPORT / (k + "-receipts.json"))
                for k in (["grid", "strength", "development"] + (["boundary"] if more else []))
            },
        )
        lock["utc"] = read_json(lockpath)["utc"] if lockpath.exists() else utc()
        digest_lock = immutable(lockpath, lock)
        print("Development locked", digest_lock, flush=True)
        if phase == "development":
            return
        immutable(
            REPORT / "audit-inputs.json",
            dict(
                development_lock=digest_lock,
                dataset_sha256=sha256(ROOT / "dataset.json"),
                inventory_sha256=sha256(REPORT / "dataset-audit.json"),
                environment_sha256=h,
            ),
        )
        audit = [(p, s, r) for p in plan["parents"] if p["split"] == "audit-v2" for s, r in INPUTS]
        assert len(audit) == 120
        run_stage("audit", audit, db, registry["methods"], context, save=True, lock=digest_lock)


def advance(registry, dev):
    """Apply the prespecified development thresholds for pooled and capped methods."""
    quality = defaultdict(list)
    for rec, s, r in dev:
        record = read_case(ART / "development" / rec["id"] / f"{s:02d}spp-r{r}", verify=False)
        for m in record["results"]:
            quality[m["method"]].append(m["scores"]["mean"]["q"])

    def mean(alias):
        """Average normalized error only after all 60 development observations are present."""
        values = quality[registry["aliases"][alias]]
        assert len(values) == 60
        return float(np.mean(values))

    result = {}
    for label in ("fixed", "retuned"):
        for k in (2, 8):
            name = f"pool/{label}/k{k}/"
            q = {v: mean(name + v) for v in ("pooled", "scalar", "firefly")}
            # The pooled rule advances only if it beats the better of the two controls by more than
            # the numerical tie tolerance.
            result[name] = dict(
                q=q, advance=q["pooled"] + CFG["tie"] < min(q["scalar"], q["firefly"])
            )
    for model in ("oidn", "1k-spatial"):
        q = {v: mean(model + "/" + v) for v in ("cap", "direct")}
        result[model] = dict(q=q, advance=q["cap"] + CFG["tie"] < q["direct"])
    return result


if __name__ == "__main__":
    start(sys.argv[1])
