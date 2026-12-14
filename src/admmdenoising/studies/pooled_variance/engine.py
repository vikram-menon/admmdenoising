"""DirectML/CPU inference for E05. This module has no reference or split access."""

from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.core.weights import _scaled_score, confidence_blend, penalty_map
from admmdenoising.models.ffdnet import HDRTransform
from admmdenoising.studies.input_preprocessing.methods import neighborhood
from admmdenoising.studies.sample_statistics.engine import adapters, continuation, digest, forward
from admmdenoising.studies.sample_statistics.maps import rgb2

from .maps import Maps


def predict(bundle, methods, models, oidn, *, prefix_check=False):
    """Yield snapshots with cumulative times and a fresh copy of each trace prefix."""
    y = bundle["beauty"]
    assert y.shape == (256, 256, 3) and y.dtype == np.float32
    signatures = {k: digest(v) for k, v in bundle.items()}
    groups = defaultdict(lambda: defaultdict(list))
    pooled = any(m["solver"] in ("pooled", "flat", "histogram", "pool-shuffled") for m in methods)
    maps = Maps(bundle, pooled)
    caps = {}
    seen = set()
    for m in methods:
        assert m["method"] not in seen
        seen.add(m["method"])
        groups[m["model"], m["sigma_255"], m["conditioning"]][m["trajectory_id"]].append(m)
        if m["solver"].startswith("cap") and m["solver"] not in caps:
            width, mult = map(int, m["solver"][3:].split("x"))
            caps[m["solver"]] = timed(
                lambda: np.ascontiguousarray(neighborhood(y, width, mult, 0.01), dtype="f")
            )
    for (model, sigma, mode), jobs in groups.items():
        with ExitStack() as stack:
            c, ct = maps.conditioning(mode, sigma) if model != "none" else (None, 0.0)
            chash = digest(c) if isinstance(c, np.ndarray) else None
            setup = warm = 0.0
            if model != "none":
                (denoise, encoded), setup = timed(
                    lambda: adapters(stack, model, models, oidn, bundle, c, HDRTransform(0.12, 4.0))
                )
                if mode == "guides":
                    assert np.array_equal(denoise.albedo, bundle["albedo"]) and np.array_equal(
                        denoise.normal, bundle["normal"]
                    )
                elif mode == "spatial":
                    assert np.array_equal(denoise.sigma.numpy()[0, 0], c)
                _, warm = timed(lambda: denoise(y))
                d, first = forward(denoise, y, encoded)
            for tid, requests in jobs.items():
                by_k = {r["step"]: r for r in requests}
                assert len(by_k) == len(requests)
                req = requests[0]
                solver, rho = req["solver"], req["rho"]
                x, prep = caps.get(solver, (y, 0.0))
                changed = np.any(x != y, axis=-1) if solver in caps else None
                w = None
                wt = 0.0
                if solver == "product":

                    def product():
                        """Scale dominance by the relative one-call residual."""
                        # Normalize by local RGB magnitude with a floor so a dark pixel cannot
                        # create an unbounded relative change.
                        g = np.sqrt(rgb2(y, d)) / np.maximum(
                            np.sqrt(np.square(y, dtype=float).mean(-1)), 0.01
                        )
                        return penalty_map(_scaled_score(maps.fire * _scaled_score(g)), rho, 0.9)

                    w, wt = timed(product)
                elif rho is not None:
                    w, wt = timed(
                        lambda: maps.weight(solver, rho, req["alpha"], req["permutation"])
                    )
                if w is not None:
                    assert (
                        np.isfinite(w).all()
                        and w.min() > 0
                        and abs(w.mean(dtype=float) - rho) < 1e-6
                    )
                whash = digest(w) if w is not None else None

                def outputs():
                    """Yield predictions and the cumulative cost at each requested step."""
                    if model == "none":
                        yield 0, x, [], 0.0
                    elif solver == "single" or solver in caps or solver == "blend":
                        z, rec = d, first
                        if solver in caps:
                            z, rec = forward(denoise, x, encoded)
                            if not changed.any():
                                assert np.array_equal(d, z)
                        wall = rec["denoiser_seconds"]
                        if solver == "blend":
                            z, extra = timed(lambda: confidence_blend(y, z, w))
                            wall += extra
                        yield 1, z, [dict(rec, step=1, solver_seconds=wall)], wall
                    elif solver == "repeat":
                        prev = y
                        trace = []
                        wall = 0.0
                        for k in range(1, max(by_k) + 1):
                            tick = perf_counter()
                            z, rec = (d, first) if k == 1 else forward(denoise, prev, encoded)
                            dz = float(np.sqrt(np.mean(np.square(z.astype(float) - prev))))
                            wall += (
                                perf_counter() - tick + (rec["denoiser_seconds"] if k == 1 else 0.0)
                            )
                            trace.append(dict(rec, step=k, z_change_rms=dz, solver_seconds=wall))
                            if k in by_k:
                                yield k, z, trace.copy(), wall
                            prev = z
                    else:
                        for k, z, trace in continuation(y, d, first, w, by_k, denoise, encoded):
                            if prefix_check:
                                _, test, _ = next(
                                    continuation(y, d, first, w, [k], denoise, encoded)
                                )
                                assert np.array_equal(test, z)
                            yield k, z, trace, trace[-1]["solver_seconds"]

                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    for k, z, trace, wall in outputs():
                        assert z.shape == y.shape and z.dtype == np.float32 and np.isfinite(z).all()
                        assert len(trace) == k
                        times = maps.charges("firefly" if solver == "product" else solver, mode)
                        times.update(
                            preprocessing_s=prep, conditioning_s=ct, weight_s=wt, inference_s=wall
                        )
                        info = dict(
                            **by_k[k],
                            **times,
                            total_s=sum(times.values()),
                            setup_s=setup,
                            warmup_s=warm,
                            denoiser_s=sum(a["denoiser_seconds"] for a in trace),
                            status="ok",
                            c_sha256=chash,
                            w_sha256=whash,
                            w_mean=float(w.mean(dtype=float)) if w is not None else None,
                            input_digest=signatures["beauty"],
                            prediction_sha256=digest(z),
                        )
                        yield info, z, trace, changed
                assert w is None or digest(w) == whash
            assert chash is None or digest(c) == chash
    assert signatures == {k: digest(v) for k, v in bundle.items()}
