"""Validate E09 and the reused frozen predictions and export case-level tables."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.maps import Maps

from .data import (
    ART,
    CFG,
    ID,
    REPORT,
    budget,
    check,
    digest,
    entries,
    immutable,
    load,
    read_json,
    sha256,
    stage,
    targets,
    verify,
)
from .eval import PRED, plan, read_case
from .models import EXPORT, PAIRS, identity
from .scores import score
from .tables import table

SCALARS = (
    "rgb_rmse",
    "raw_rgb_rmse",
    "q",
    "dim_rmse",
    "dim_bias",
    "highlight_mae",
    "highlight_bias",
    "lost_highlights",
    "eligible_highlights",
    "psnr_db",
    "ssim",
    "persistent_pos",
    "new_pos",
    "persistent_neg",
    "new_neg",
    "excess_pos",
    "excess_neg",
)


def replay_pair(tag, dev, h, stream):
    """Reload linear prediction bytes; replay E08 scores and independently check RMSE and masks."""
    from skimage.metrics import structural_similarity

    from admmdenoising.core.weights import LUMA
    from admmdenoising.studies.bright_dark_errors.metrics import display_rgb

    ck = EXPORT / (tag + "-1000.json")
    results = []
    ssim_errors = []
    for i, e in enumerate(dev):
        receipt = PRED / tag / e["case"] / "receipt.json"
        if stream:
            while not receipt.exists():
                budget()
                time.sleep(3)
        r, images, info = read_case(tag, e, h, read_json(ck)["sha256"], True)
        raw_bundle = load(e, "dev-v2")
        raw = raw_bundle["beauty"]
        refs = targets(e, "dev-v2")
        check(r["target_sha256"] == {k: digest(v) for k, v in refs.items()}, e)
        m = Maps(raw_bundle, need_pool=False)
        for k, v in r["predictions"].items():
            s = v["solver"]
            c = (
                np.full(raw.shape[:2], 15 / 255, dtype="f")
                if v["conditioning"] == "uniform"
                else m.conditioning("spatial", 15)[0]
            )
            w = None if s == "single" else digest(m.weight(s, 1.0, 0.9 if s == "firefly" else 0.0))
            check(
                v["input_digest"] == digest(raw)
                and v["w_sha256"] == w
                and v["c_sha256"] == digest(c),
                (e, k),
            )
            trace = v["trace"]
            check(
                len(trace) == (1 if s == "single" else 8)
                and all(all(np.isfinite(x) for x in t.values()) for t in trace),
                k,
            )
        rescored, _ = score(images, raw, refs)
        check(
            {(t["key"], t["reference"]): t for t in rescored}
            == {(t["key"], t["reference"]): t for t in r["scores"]},
            e,
        )
        for row in r["scores"]:
            t = refs[row["reference"]]
            a = images[row["key"]]
            rms = np.sqrt(np.mean(np.square(a - t)))
            check(
                abs(rms - row["rgb_rmse"]) < 1e-14
                and abs(rms / np.sqrt(np.mean(np.square(raw - t))) - row["q"]) < 1e-13,
                e,
            )
            if i == 0:
                cutoff = np.maximum(0.02, 0.5 * (t @ LUMA))
                before, after = (raw - t) @ LUMA, (a - t) @ LUMA
                # Multiplying by the sign lets one positive-threshold test check both too-bright
                # and too-dark residuals.
                for sign, f in (("pos", 1), ("neg", -1)):
                    hit = f * before > cutoff
                    changed = f * after > cutoff
                    check(
                        row["persistent_" + sign] == (hit & changed).sum()
                        and row["new_" + sign] == (~hit & changed).sum(),
                        e,
                    )
                diff = abs(
                    structural_similarity(
                        display_rgb(t),
                        display_rgb(a),
                        channel_axis=2,
                        win_size=11,
                        sigma=1.5,
                        gaussian_weights=True,
                        data_range=1.0,
                        use_sample_covariance=False,
                    )
                    - row["ssim"]
                )
                check(diff < 1e-10, diff)
                ssim_errors.append(float(diff))
        for arm in ("uniform", "spatial"):
            d = images[arm + "-scalar"].astype(float) - images[arm + "-single"]
            check(
                r["identity"][arm]
                == dict(rgb_max=float(np.abs(d).max()), rgb_rms=float(np.sqrt(np.mean(d * d)))),
                e,
            )
        results.append(dict(case=e["case"], receipt=sha256(receipt), archive=r["archive_sha256"]))
        if (i + 1) % 20 == 0:
            print(tag, i + 1, budget(), flush=True)
    out = dict(
        records=results,
        images=360,
        replayed=1080,
        ssim_checks=len(ssim_errors),
        ssim_max=max(ssim_errors),
    )
    immutable(REPORT / ("replay-" + tag + ".json"), out)


def join(e, s, m, tag, source, path, checkpoint, model, archive, times):
    """Link a score to its fit, checkpoint, prediction array and timing record."""
    old = tag == "frozen"
    dist, seed = ("frozen", "") if old else identity(tag)
    c, solver = m["conditioning"], m["solver"]
    group = "frozen" if old else dist + "-" + c
    method = group + "/" + solver
    return dict(
        run=ID,
        dataset="v2",
        **e,
        layout=e["parent"],
        method=method,
        model=group,
        training_seed=seed,
        distribution=dist,
        conditioning=c,
        solver=solver,
        alpha_C=0.9 if c == "spatial" else 0.0,
        alpha_W=0.9 if solver == "firefly" else 0.0,
        score_type="firefly" if solver == "firefly" else "none",
        sigma_255=m["sigma_255"],
        step=m["step"],
        rho=m["rho"],
        checkpoint=checkpoint,
        model_sha256=model,
        inference_source=source,
        prediction=path,
        array=m["array"] if old else s["key"],
        prediction_sha256=m["prediction_sha256"],
        archive_sha256=archive,
        input_digest=m["input_digest"],
        w_sha256=m["w_sha256"],
        c_sha256=m.get("c_sha256"),
        total_s=m["source_total_s"] if old else m["setup_s"] + m["map_s"] + m["solver_s"],
        denoiser_s=m.get("denoiser_s"),
        solver_s=m.get("solver_s"),
        map_s=m.get("map_s"),
        setup_s=m.get("setup_s"),
        case_score_s=times.get("score_s"),
        status="ok",
        **s,
    )


def collect(dev, h):
    """Combine verified trained and frozen results into case and trajectory tables."""
    rows, traces, scalars, frozen = [], [], [], []
    registry = read_json(REPORT / "model-registry.json")
    models = {m["id"]: m for m in registry["models"]}
    checks = read_json(REPORT / "frozen-verification.json")["logs"]
    for tag in PAIRS:
        receipts = read_json(REPORT / (tag + ".json"))
        audit = {r["case"]: r for r in read_json(REPORT / ("replay-" + tag + ".json"))["records"]}
        check(len(audit) == len(receipts["receipts"]) == 60, "Receipts")
        for e in dev:
            d = PRED / tag / e["case"]
            rec, _, info = read_case(tag, e, h, receipts["checkpoint"])
            verify(d / "receipt.json", receipts["receipts"][e["case"]])
            check(
                audit[e["case"]]["receipt"] == sha256(d / "receipt.json")
                and audit[e["case"]]["archive"] == rec["archive_sha256"],
                d,
            )
            for s in rec["scores"]:
                m = rec["predictions"][s["key"]]
                model = models[tag + "-" + m["conditioning"]]
                check(model["checkpoint_sha256"] == info["checkpoint"], tag)
                rows.append(
                    join(
                        e,
                        s,
                        m,
                        tag,
                        ID,
                        (d / "predictions.npz").as_posix(),
                        info["checkpoint"],
                        model["model_sha256"],
                        rec["archive_sha256"],
                        info,
                    )
                )
            for k, m in rec["predictions"].items():
                for step in m["trace"]:
                    # A direct call has no ADMM residuals. Keep these five fields empty.
                    columns = dict.fromkeys(
                        ("primal_rms", "dual_rms", "x_change_rms", "z_change_rms", "u_change_rms")
                    )
                    columns.update(step)
                    traces.append(
                        dict(
                            pair=tag,
                            case=e["case"],
                            key=k,
                            prediction_sha256=m["prediction_sha256"],
                            **columns,
                        )
                    )
            for a, v in rec["identity"].items():
                r = {(s["key"], s["reference"]): s for s in rec["scores"]}
                for ref in CFG["references"]:
                    x, y = r[a + "-scalar", ref], r[a + "-single", ref]
                    scalars.append(
                        dict(
                            pair=tag,
                            conditioning=a,
                            case=e["case"],
                            reference=ref,
                            delta_q=x["q"] - y["q"],
                            delta_rmse=x["rgb_rmse"] - y["rgb_rmse"],
                            **v,
                        )
                    )
    for e in dev:
        f = ART / "frozen" / e["case"] / "scores.json"
        verify(f, checks[e["case"]]["sha256"])
        rec = read_json(f)
        check(rec["entry"] == e and rec["archive"] == checks[e["case"]]["archive"], e)
        checked = set()
        for s in rec["rows"]:
            m = rec["metadata"][s["key"]]
            if m["prediction"] not in checked:
                verify(Path(m["prediction"]), rec["archive"])
                checked.add(m["prediction"])
            frozen.append(
                join(
                    e,
                    s,
                    m,
                    "frozen",
                    "e06-20261212-transfer",
                    m["prediction"],
                    m["checkpoint"],
                    m["checkpoint"],
                    rec["archive"],
                    checks[e["case"]],
                )
            )
    keys, common = set(), {}
    for r in rows + frozen:
        k = (r["case"], r["reference"], r["method"], r["training_seed"])
        check(k not in keys, k)
        keys.add(k)
        sig = tuple(
            r[a]
            for a in (
                "input_digest",
                "ref_a_sha256",
                "ref_b_sha256",
                "raw_rgb_rmse",
                "p25",
                "p99",
                "raw_neg",
                "raw_pos",
                "eligible_highlights",
                "dim_n",
                "highlight_n",
            )
        )
        check(common.setdefault(k[:2], sig) == sig, k)
        for sign in ("pos", "neg"):
            check(
                r["persistent_" + sign] + r["new_" + sign] == r["output_" + sign]
                and r["raw_" + sign] + r["eligible_new_" + sign] == 65536,
                k,
            )
    check(
        len(rows) == 6480
        and len(frozen) == 540
        and len(common) == 180
        and len(scalars) == 2160
        and len(traces) == 12240,
        "Export totals",
    )
    table("artifact-metrics.csv.gz", rows)
    table("frozen-artifact-metrics.csv.gz", frozen)
    table(
        "per-case.csv.gz",
        (
            {
                k: v
                for k, v in r.items()
                if k in SCALARS
                or k
                in (
                    "run",
                    "dataset",
                    "case",
                    "split",
                    "parent",
                    "layout",
                    "family",
                    "spp",
                    "repeat",
                    "resolution",
                    "first_seed",
                    "last_seed",
                    "reference",
                    "method",
                    "distribution",
                    "training_seed",
                    "model",
                    "conditioning",
                    "solver",
                    "sigma_255",
                    "alpha_W",
                    "alpha_C",
                    "score_type",
                    "rho",
                    "step",
                    "checkpoint",
                    "model_sha256",
                    "prediction",
                    "prediction_sha256",
                    "archive_sha256",
                    "array",
                    "total_s",
                    "solver_s",
                    "setup_s",
                    "map_s",
                    "denoiser_s",
                    "case_score_s",
                    "inference_source",
                    "input_sha256",
                    "ref_a_sha256",
                    "ref_b_sha256",
                    "input_digest",
                    "status",
                )
            }
            for r in rows + frozen
        ),
    )
    table("traces.csv.gz", traces)
    table("scalar-identity.csv", scalars)
    result = dict(
        verified_models=12,
        per_model=180,
        predictions=len(rows) // 3,
        frozen_predictions=len(frozen) // 3,
        scores=len(rows),
        frozen_scores=len(frozen),
        recomputed_trained_scores=6480,
        common_masks=len(common),
        independent_ssim_checks=108,
        parents=10,
        cases=60,
        identity_checks=len(scalars) // 3,
        trace_rows=len(traces),
        max_identity={
            k: max(abs(r[k]) for r in scalars)
            for k in ("rgb_max", "rgb_rms", "delta_q", "delta_rmse")
        },
        actual_trained_calls=10800,
        logical_steps=12240,
        failures=0,
        missing=0,
        exclusions=0,
        nonfinite=0,
        zero_raw=0,
        attempted=2160,
        deferred=0,
    )
    immutable(REPORT / "coverage.json", result)
    print(result)


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    cv2.setNumThreads(1)
    dev = entries("dev-v2")
    h = plan()
    prior = REPORT / "export-scores-plan.json"
    if prior.exists():
        verify(
            REPORT / "e09_collect.py.txt",
            read_json(prior)["policy"]["code"]["src/admmdenoising/e09_collect.py"],
        )
    stage(
        "flat-scores",
        [source_file("e09_collect.py"), source_file("e09_tables.py")],
        inference=h,
        replay_plan=sha256(prior) if prior.exists() else None,
        correction="Blank ADMM-only fields for direct calls before the first combined CSV export.",
    )
    if action in ("stream", "replay"):
        for tag in PAIRS:
            replay_pair(tag, dev, h, action == "stream")
    elif action == "collect":
        collect(dev, h)
    else:
        raise ValueError(action)
