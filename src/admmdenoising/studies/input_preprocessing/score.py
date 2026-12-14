"""Rescore the saved E04 images and audit the original controls under each reference."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256
from admmdenoising.core.metrics import HDRMetrics, rms
from admmdenoising.core.weights import LUMA
from admmdenoising.studies.iteration_count.run import Trajectory
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    check_observation,
    read_references,
    require_hash,
)
from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case

from .run import check_lock, verify_history
from .select import select, write_csv


def historical(plan, report):
    """Load the prior score tables only after E04 selection is locked."""
    e2 = Path(plan["e02_report"])
    e1 = report.parents[1] / "E01/e01-20261211-cpu"
    e3 = Path(plan["config"]["e03_report"]) / "estimators"
    require_hash(e1 / "verification.json", read_json(e2 / "run.json")["e01_verification_sha256"])
    require_hash(
        e1 / "per-case.csv", read_json(e1 / "verification.json")["table_sha256"]["per-case"]
    )
    require_hash(e2 / "per-case.csv", plan["e02_scores"])
    require_hash(e3 / "per-case.csv", plan["e03_scores"])
    aliases = {}
    for t in plan["methods"]["8"]:
        if t["preprocessing"]:
            continue
        model, solver = t["model"], t["solver"]
        solver = "single" if solver == "direct" else solver
        name = t["method"]
        if name == "raw":
            aliases[1, "raw", 0] = aliases[2, "raw", 0] = name
            continue
        if "historical" in name or solver == "single":
            c = "guides" if model == "oidn" else "spatial"
            aliases[1, f"{model}-{c}-{solver}", t["step"]] = name
        if solver != "pooled-relative":
            job = Trajectory(
                model, 15 if model == "1k-spatial" else None, solver, t["rho"], t["alpha"]
            )
            aliases[2, job.key, t["step"]] = name
        if t["e03_setting"]:
            aliases[3, t["e03_setting"], t["solver"]] = name

    original = {}
    for idx, root in enumerate((e1, e2, e3), 1):
        with (root / "per-case.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = (
                    (idx, r["method"], int(r["step"]))
                    if idx < 3
                    else (idx, r["setting"], r["control"])
                )
                if k not in aliases:
                    continue
                key = (idx, r["case"], aliases[k], r["reference"])
                assert key not in original and r["status"] == "ok"
                if idx == 3:
                    assert r["uses_reference"] == "False" and not r["map_reference"]
                original[key] = r
    assert len(original) == len(aliases) * 30 * 3, (len(original), len(aliases))
    return original


class Evaluation:
    """Cache the raw outlier masks and HDR scoring regions for one reference."""

    def __init__(self, target, bundle, fixed):
        """Classify raw luminance errors once for use across all preprocessed outputs."""
        self.metric = m = HDRMetrics(target, bundle["samples"], fixed)
        raw = bundle["beauty"].astype(float) - target
        self.raw_rmse = rms(raw)
        err = raw @ LUMA
        self.raw_positive = err > m.outlier_threshold
        self.raw_negative = err < -m.outlier_threshold
        self.eligible = m.highlight & ~(self.raw_positive | self.raw_negative)
        # Require both endpoints of a finite difference to be dim. This keeps a bright boundary
        # from dominating the dim-region gradient error.
        self.vertical = m.dim[1:] & m.dim[:-1]
        self.horizontal = m.dim[:, 1:] & m.dim[:, :-1]

    def measure(self, image):
        """Count corrected and new errors and compute regional scores on the original masks."""
        m = self.metric
        diff = image.astype(float) - m.reference
        e = diff @ LUMA
        pos, neg = e > m.outlier_threshold, e < -m.outlier_threshold
        error = rms(diff)
        grad = np.concatenate(
            [np.diff(e, axis=0)[self.vertical], np.diff(e, axis=1)[self.horizontal]]
        )
        result = dict(
            rgb_rmse=error,
            raw_rgb_rmse=self.raw_rmse,
            zero_raw_error=self.raw_rmse == 0,
            q=error / self.raw_rmse if self.raw_rmse else None,
            luminance_rmse=rms(e),
            bias=float(e.mean()),
            bright_outliers=int(pos.sum()),
            surviving=int((pos & self.raw_positive).sum()),
            new_positive=int((pos & ~self.raw_positive).sum()),
            negative_outliers=int(neg.sum()),
            new_negative=int((neg & ~self.raw_negative).sum()),
            overshoot=int((self.raw_positive & neg).sum()),
            eligible_highlights=int(self.eligible.sum()),
            lost_highlights=int((self.eligible & neg).sum()),
            highlight_mae=float(np.abs(e[m.highlight]).mean()),
            dim_edges=len(grad),
            dim_gradient_rmse=rms(grad) if len(grad) else None,
        )
        for region in ("dim", "dim_low_variance", "highlight"):
            region_error = e[getattr(m, region)]
            result.update(
                {
                    region + "_rmse": rms(region_error),
                    region + "_bias": float(region_error.mean()),
                    region + "_pixels": int(region_error.size),
                }
            )
        assert result["bright_outliers"] == result["surviving"] + result["new_positive"]
        assert all(v is None or np.isfinite(v) for v in result.values())
        return result


def compare_archive(old, row, record):
    """Cross-check a reused control against its archived measurements."""
    for idx in (1, 2, 3):
        r = old.pop((idx, row["case"], row["method"], row["reference"]), None)
        if r is None:
            continue
        assert (
            r["input_sha256"] == row["input_sha256"]
            and r["dataset_sha256"] == row["dataset_sha256"]
        )
        if r["model"] != "raw":
            assert r["checkpoint_sha256"] == row["checkpoint_sha256"]
        if idx == 3:
            assert r["prediction_sha256"] == record["e03"]["sha256"]
            assert r["prediction_id"] == row["prediction_hash"][:24]
        delta = row["rgb_rmse"] - float(r["rgb_rmse"])
        assert abs(delta) <= (1e-15 if idx == 3 else 1e-6), (idx, row["case"], row["method"], delta)
        assert abs(float(r["raw_rgb_rmse"]) - row["raw_rgb_rmse"]) < 1e-15
        yield dict(
            source=f"E0{idx}",
            case=row["case"],
            method=row["method"],
            reference=row["reference"],
            historical_rmse=r["rgb_rmse"],
            rgb_rmse=row["rgb_rmse"],
            difference=delta,
        )


def score(plan, artifact, report):
    """Rescore linear images under each reference and audit the reused predictions."""
    h = sha256(report / "run.json")
    cfg = plan["config"]
    guard = check_lock(report, artifact, h)
    verify_history(cfg)
    for name, fingerprint in plan["source_sha256"].items():
        require_hash(Path(name), fingerprint)
    schedule = read_json(report / "legacy-plan.json")
    assert (
        schedule["lock"] == guard
        and schedule["run_sha256"] == h
        and schedule["methods"] == plan["methods"]
    )
    sel = read_json(report / "selection.json")
    replay = read_json(report / "replay.json")
    assert replay["run_sha256"] == h and replay["exact_replay"]
    assert replay["checks"] == read_json(report / "pilot.json")["checks"]
    inventory = list(case_inventory(Path(cfg["legacy_root"])))
    assert [e for _, e in inventory] == plan["cases"]
    old = historical(plan, report)
    rows, traces, archives, coverage, receipts = [], [], [], [], {}
    for case, info in inventory:
        split, folder = info["split"], artifact / case.key
        record = read_case(
            folder,
            dict(
                case=case.key,
                input_sha256=info["input_sha256"],
                split=split,
                run_sha256=h,
                schedule_sha256=h
                if split == "development"
                else sha256(report / "legacy-plan.json"),
            ),
        )
        expected = plan["methods"][str(case.spp)]
        assert [
            {k: r[k] for k in m} for r, m in zip(record["rows"], expected, strict=True)
        ] == expected
        assert all(r["status"] == "ok" for r in record["rows"])
        archive = record["e03"]
        require_hash(Path(archive["path"]), archive["sha256"])
        require_hash(Path(archive["path"]).with_name("receipt.json"), archive["receipt"])
        receipts[case.key] = dict(
            receipt=sha256(folder / "receipt.json"),
            bundle=record["arrays_sha256"],
            e03=archive,
            conditioning=record["conditioning_sha256"],
            warmup_s=record["warmup_s"],
            bytes=record["bytes"],
        )
        bundle = case.observation()
        check_observation(bundle, 256, case.spp)
        assert {k: digest(v) for k, v in bundle.items()} == record["inputs"]
        shared = {
            k: info[k]
            for k in (
                "case",
                "layout",
                "family",
                "parent_scene",
                "resolution",
                "spp",
                "repeat",
                "input_sha256",
                "split",
            )
        }
        targets = read_references(case)
        evaluators = {
            ref: Evaluation(t, bundle, plan["settings"]["ffdnet"]["fixed"])
            for ref, t in targets.items()
        }
        path = folder / "arrays.npz"
        with np.load(path, allow_pickle=False) as images:
            assert np.array_equal(images["raw"], bundle["beauty"])
            for field, key in (("C", "conditioning"), ("firefly", "score"), ("pooled", "pooled")):
                assert digest(images[field]) == record[key + "_sha256"]
            for r in record["rows"]:
                key, model = r["method"], r["model"]
                image = images[key]
                assert digest(image) == r["prediction_hash"] and image.dtype == np.float32
                assert image.shape == (256, 256, 3) and np.isfinite(image).all()
                asset = plan["assets"].get(model, {})
                spatial = model == "1k-spatial"
                tags = dict(
                    run=plan["run_id"],
                    dataset_sha256=plan["dataset_sha256"],
                    **shared,
                    checkpoint_sha256=asset.get("sha256"),
                    training_seed=asset.get("training_seed"),
                    checkpoint_state_key=asset.get("state_key"),
                    training_updates=asset.get("updates"),
                    conditioning="positive" if spatial else "guides" if model == "oidn" else "none",
                    alpha_c=0.9 if spatial else None,
                    sigma_255=15 if spatial else None,
                    score="pooled-relative"
                    if r["solver"] == "pooled-relative"
                    else "firefly"
                    if r["alpha"]
                    else None,
                    prediction_path=path.as_posix(),
                    prediction_sha256=record["arrays_sha256"],
                    prediction_key=key,
                )
                history = record["traces"].get(key, [])
                assert [t["step"] for t in history] == list(range(1, r["calls"] + 1))
                for step in history:
                    if r["solver"] in ("scalar", "firefly", "pooled-relative"):
                        assert all(
                            np.isfinite(step[x + "_rms"])
                            for x in ("primal", "dual", "x_change", "z_change", "u_change")
                        )
                    traces.append(dict(split=split, case=case.key, method=key, **step))
                for ref, ev in evaluators.items():
                    values = ev.measure(image)
                    row = dict(
                        **tags, **r, reference=ref, reference_sha256=digest(targets[ref]), **values
                    )
                    # Independent historical scorer for all rows of the replay cases.
                    if case.key in cfg["smoke_cases"]:
                        for name, value in ev.metric.measure(image).items():
                            assert abs(values[name] - value) < 1e-15
                    if not r["prep_family"]:
                        archives.extend(compare_archive(old, row, record))
                    rows.append(row)
        coverage.append(
            dict(
                split=split,
                case=case.key,
                expected=len(expected),
                completed=len(record["rows"]),
                timed_calls=sum(r["calls"] for r in record["rows"]),
                warmups=len(record["warmup_s"]),
                saved_bytes=record["bytes"],
                matched_e03=sum(bool(t["e03_setting"]) for t in expected),
            )
        )
        print(case.key, "verified", len(expected), "predictions")
    assert not old
    assert (
        len(rows)
        == plan["planned_scoring_rows"]
        == len({(r["case"], r["method"], r["reference"]) for r in rows})
    )
    assert (
        len(traces)
        == plan["planned_calls"]
        == len({(r["case"], r["method"], r["step"]) for r in traces})
    )
    for split, n in plan["planned_prediction_cells"].items():
        assert sum(c["completed"] for c in coverage if c["split"] == split) == n
    recomputed = select(
        [r for r in rows if r["split"] == "development" and r["reference"] == "A"], cfg
    )
    assert all(sel[k] == v for k, v in recomputed.items())
    write_csv(report / "per-case.csv", rows)
    write_csv(report / "traces.csv", traces)
    write_csv(report / "historical-parity.csv", archives)
    write_csv(report / "coverage.csv", coverage)
    checks = dict(
        receipts=receipts,
        score_rows=len(rows),
        calls=len(traces),
        warmups=sum(c["warmups"] for c in coverage),
        bytes=sum(c["saved_bytes"] for c in coverage),
        zero_raw=sum(r["zero_raw_error"] for r in rows),
        historical_rows=dict(Counter(r["source"] for r in archives)),
        historical_max_abs={
            k: max(abs(r["difference"]) for r in archives if r["source"] == k)
            for k in ("E01", "E02", "E03")
        },
        e03_max_rms=max(r["e03_rms"] or 0 for r in rows),
        first_step_max_rms=max(r["first_rms"] or 0 for r in rows),
        max_clipping={
            k: max(t[k] or 0 for t in traces)
            for k in (
                "input_negative_fraction",
                "input_above_white_fraction",
                "output_encoded_clipped_fraction",
            )
        },
    )
    return rows, checks
