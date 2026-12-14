"""E04 execution. Read only non-oracle E03 estimates for identical controls."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.core.experiment_data import sha256
from admmdenoising.core.metrics import rms
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import HDRTransform, spatial_sigma
from admmdenoising.studies.iteration_count.run import Trajectory, trajectory
from admmdenoising.studies.pilot_checkpoints.run import check_observation, compare_arrays
from admmdenoising.studies.sample_statistics.engine import adapters, continuation, digest, forward
from admmdenoising.studies.sample_statistics.run import read_case

from .methods import MODELS, design, grid, luminance_statistics, pooled_score, preprocess


def archived(plan, case, methods, maps):
    """Recover matching non-oracle E03 controls and their archive fingerprints."""
    cfg = plan["config"]
    folder = (
        Path("artifacts/training/followups/E03")
        / Path(cfg["e03_report"]).name
        / "estimators"
        / case["case"]
    )
    record = read_case(folder)
    meta = record["metadata"]
    for field in ("case", "input_sha256", "split"):
        assert meta[field] == case[field]
    assert meta["run_sha256"] == cfg["e03_run_sha256"]
    expected = plan["e03_legacy_plan"] if case["split"] == "legacy" else meta["run_sha256"]
    assert meta["schedule_sha256"] == expected
    # Keep estimator records separate from the reference-assisted diagnostics in the earlier run.
    items = {
        (t["setting"], t["control"]): t for t in record["rows"] if t["section"] == "estimators"
    }
    assert len(items) == 396
    path = folder / "arrays.npz"
    verified = dict(
        path=path.as_posix(),
        sha256=record["arrays_sha256"],
        receipt=sha256(folder / "receipt.json"),
    )
    output = {}
    with np.load(path, allow_pickle=False) as saved:
        for name, value in maps.items():
            key = record["aliases"][name]
            assert digest(value)[:24] == key and np.array_equal(value, saved[key]), name
        for t in methods:
            if not t["e03_setting"]:
                continue
            row = items[t["e03_setting"], t["solver"]]
            assert not row["uses_reference"] and not row["map_reference"]
            assert row["model"] == t["model"] and row["step"] == t["step"]
            assert row["conditioning"] == ("positive" if t["model"] == "1k-spatial" else "guides")
            if row["wid"]:
                score = maps[
                    "score/pooled-relative" if t["solver"] == "pooled-relative" else "score/firefly"
                ]
                weight = penalty_map(score, t["rho"], t["alpha"])
                assert np.array_equal(saved[row["wid"]], weight)
            image = saved[row["pid"]]
            assert digest(image)[:24] == row["pid"]
            output[t["method"]] = image
    assert len(output) == 12
    return output, verified


def predict(plan, case, bundle, models, oidn):
    """Only the original observation supplies samples, guides, and C."""
    cfg = plan["config"]
    check_observation(bundle, case["resolution"], case["spp"])
    fingerprints = {name: digest(value) for name, value in bundle.items()}
    methods = list(design(cfg, case["spp"]))
    samples, y = bundle["samples"], bundle["beauty"]
    (lum, mean, fire), ft = timed(lambda: luminance_statistics(samples, cfg["floor"]))
    pooled, pool_times = pooled_score(bundle, lum, mean, cfg["floor"])
    c, ct = timed(lambda: spatial_sigma(penalty_map(fire, 1.0, 0.9), 1.0, 15 / 255))
    original_c = digest(c)
    maps = {"score/firefly": fire, "score/pooled-relative": pooled, "C/1k-spatial/positive": c}
    previous, archive = archived(plan, case, methods, maps)
    images = {"raw": y, "C": c, "firefly": fire, "pooled": pooled}
    prep_times = {"": 0.0}
    for spec in grid(cfg, case["spp"]):
        value, seconds = timed(lambda: preprocess(cfg, spec, samples, y, lum, fire))
        assert value.shape == y.shape and value.dtype == np.float32 and np.isfinite(value).all()
        images["alone-" + spec[0]] = value
        prep_times[spec[0]] = seconds

    results, traces, warmups = [], {}, {}

    def save(t, trace=(), inference=0.0, penalty=0.0, setup=0.0, first_rms=None, archive_rms=None):
        """Attach setup costs and first-call checks to the requested solver step."""
        name, family = t["method"], t["prep_family"]
        assert len(trace) == t["step"] and np.isfinite(images[name]).all()
        times = dict(
            statistics_s=ft
            if t["model"] == "1k-spatial"
            or family == "attenuate"
            or t["solver"] in ("firefly", "blend")
            else 0.0,
            conditioning_s=ct if t["model"] == "1k-spatial" else 0.0,
            preprocessing_s=prep_times[t["preprocessing"]],
            penalty_s=penalty,
            inference_s=inference,
        )
        times.update(
            {k: v if t["solver"] == "pooled-relative" else 0.0 for k, v in pool_times.items()}
        )
        results.append(
            dict(
                **t,
                status="ok",
                calls=len(trace),
                **times,
                total_s=sum(times.values()),
                denoiser_s=sum(r["denoiser_seconds"] for r in trace),
                setup_s=setup,
                first_rms=first_rms,
                e03_rms=archive_rms,
                prediction_hash=digest(images[name]),
            )
        )
        if trace:
            traces[name] = trace

    for t in methods:
        if t["model"] == "none":
            save(t)
    for model in MODELS:
        with ExitStack() as stack:
            noise = c if model == "1k-spatial" else None
            (denoise, encoded), setup = timed(
                lambda: adapters(stack, model, models, oidn, bundle, noise, HDRTransform(0.12, 4.0))
            )
            if noise is None:
                assert np.array_equal(denoise.albedo, bundle["albedo"])
                assert np.array_equal(denoise.normal, bundle["normal"])
            else:
                assert np.array_equal(denoise.sigma.numpy()[0, 0], c)
            _, warmups[model] = timed(lambda: denoise(y))
            direct = None
            for t in methods:
                if t["model"] != model:
                    continue
                name, solver, k = t["method"], t["solver"], t["step"]
                x = images["alone-" + t["preprocessing"]] if t["preprocessing"] else y
                w, wt = None, 0.0
                if t["alpha"]:
                    score = pooled if solver == "pooled-relative" else fire
                    w, wt = timed(lambda: penalty_map(score, t["rho"], t["alpha"]))
                elif solver == "scalar":
                    w = np.full(y.shape[:2], t["rho"], np.float32) if t["e03_setting"] else t["rho"]

                # Measure a whole fresh prefix per method. For an E03 match use
                # its exact x1=y convention and keep the archived array for quality.
                diff, parity = None, None
                if t["e03_setting"] and k > 1:
                    first, info = forward(denoise, y, encoded)
                    _, image, trace = next(continuation(y, first, info, w, [k], denoise, encoded))
                    seconds = trace[-1]["solver_seconds"]
                    trace = [
                        dict(
                            step=r["step"],
                            input_negative_fraction=r["negative"],
                            input_above_white_fraction=r["above_white"],
                            output_encoded_clipped_fraction=r["clipped"],
                            **{
                                k: v
                                for k, v in r.items()
                                if k.endswith("_rms") or k == "denoiser_seconds"
                            },
                        )
                        for r in trace
                    ]
                else:
                    job = Trajectory(
                        model,
                        15 if noise is not None else None,
                        "single" if solver == "direct" else solver,
                        t["rho"],
                        t["alpha"],
                    )
                    steps = range(1, k + 1) if solver == "repeat" else [k]
                    snapshots, trace, seconds = trajectory(
                        x, denoise, job, steps, w, encoded, 4.0 if noise is not None else None
                    )
                    first, image = snapshots[1], snapshots[k]
                    if solver == "repeat":
                        for j, r in enumerate(trace, 1):
                            prev = y if j == 1 else snapshots[j - 1]
                            r["z_change_rms"] = rms(snapshots[j].astype(float) - prev)
                if solver == "direct":
                    direct = image
                elif k > 1:
                    diff = rms(first.astype(float) - direct)
                    assert compare_arrays(first, direct, cfg)[1], (name, diff)
                if name in previous:
                    parity = rms(image.astype(float) - previous[name])
                    assert parity < cfg["archive_rmse_atol"], (name, parity)
                    image = previous[name]
                images[name] = image
                save(t, trace, seconds, wt, setup, diff, parity)

    assert fingerprints == {name: digest(value) for name, value in bundle.items()}
    assert digest(c) == original_c
    assert [r["method"] for r in results] == [t["method"] for t in methods]
    return dict(
        rows=results,
        traces=traces,
        warmup_s=warmups,
        e03=archive,
        inputs=fingerprints,
        conditioning_sha256=digest(c),
        score_sha256=digest(fire),
        pooled_sha256=digest(pooled),
    ), images
