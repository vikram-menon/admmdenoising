"""Execute comparable calls with the E05 masks, map and exact-first-call semantics."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.studies.input_preprocessing.methods import adaptive_gmon, neighborhood
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, digest, forward

from .adapters import bind
from .plan import OIDNS


def conditions(maps, m):
    """Select the fixed noise input or defer conditioning to native guides."""
    if m["model"] in (*OIDNS, "optix", "none"):
        return None, 0.0
    return maps.conditioning(m["conditioning"], m["sigma_255"])


def weight(maps, m):
    """Build the requested scalar, guided or permuted map for an iterative method."""
    if m["rho"] is None:
        return None
    return maps.weight(m["solver"], m["rho"], m["alpha"], m["permutation"])


def array_hash(x):
    """Record a digest for spatial conditioning and leave scalar receipts empty."""
    return digest(x) if isinstance(x, np.ndarray) else None


def preprocessing(bundle, solver):
    """Apply the requested ray estimator and record where it changed the observation."""
    y = bundle["beauty"]
    x = y
    trim = {}
    t = perf_counter()
    if solver == "gmon":
        samples = bundle["samples"]
        x, _, a = adaptive_gmon(samples, 5)
        trim = dict(
            group_sizes="/".join(str(len(samples[j::5])) for j in range(5)),
            fraction_trimmed=float((a > 0).mean()),
            groups_removed_fraction=float((2 * a / 5).mean()),
            pixels_trimmed=int((a > 0).any(-1).sum()),
        )
    elif solver.startswith("cap"):
        w, c = map(int, solver[3:].split("x"))
        x = neighborhood(y, w, c, 0.01)
    else:
        return y, 0.0, trim, None
    x = np.ascontiguousarray(x, dtype="f")
    return x, perf_counter() - t, trim, (x != y).any(-1)


def execute(resources, bundle, methods, maps=None):
    """Only raw samples and low-spp AOVs are in scope. One prefix per trajectory."""
    y = bundle["beauty"]
    assert set(bundle) == {"beauty", "normal", "albedo", "depth", "valid", "samples"}
    baseline = {k: digest(a) for k, a in bundle.items()}
    maps = maps or Maps(bundle)
    groups = defaultdict(lambda: defaultdict(dict))
    for m in methods:
        jobs = groups[m["model"], m["sigma_255"], m["conditioning"]][m["trajectory_id"]]
        assert m["step"] not in jobs
        jobs[m["step"]] = m
    for (model, sigma, mode), trajs in groups.items():
        m = next(iter(next(iter(trajs.values())).values()))
        c, ct = conditions(maps, m)
        ch = array_hash(c)
        start = perf_counter()
        from contextlib import nullcontext

        cm = nullcontext((None, None)) if model == "none" else bind(resources, model, bundle, c)
        with cm as (denoise, encoded):
            setup = perf_counter() - start
            direct = None
            for tid, jobs in trajs.items():
                req = next(iter(jobs.values()))
                solver = req["solver"]
                x, prep, stats, changed = preprocessing(bundle, solver)
                w, wt = timed(lambda: weight(maps, req))
                wh = array_hash(w)
                if w is not None:
                    assert (
                        abs(w.mean(dtype=float) - req["rho"]) < 1e-6
                        and w.min() > 0
                        and np.isfinite(w).all()
                    )
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        if model == "none":
                            outputs = [(0, x, [])]
                        else:
                            # Reuse the direct prediction only for the original
                            # observation. A preprocessing arm changes the first
                            # input even with the same noise setting.
                            if x is y and direct is None:
                                direct = forward(denoise, y, encoded)
                            d, first = direct if x is y else forward(denoise, x, encoded)
                            if w is None:
                                outputs = [
                                    (
                                        1,
                                        d,
                                        [
                                            dict(
                                                first,
                                                step=1,
                                                solver_seconds=first["denoiser_seconds"],
                                            )
                                        ],
                                    )
                                ]
                            else:
                                outputs = continuation(y, d, first, w, jobs, denoise, encoded)
                        for k, z, trace in outputs:
                            assert (
                                z.shape == y.shape
                                and z.dtype == np.float32
                                and np.isfinite(z).all()
                            )
                            costs = maps.charges(solver, mode)
                            wall = trace[-1]["solver_seconds"] if trace else 0.0
                            costs.update(
                                preprocessing_s=prep,
                                conditioning_s=ct,
                                weight_s=wt if w is not None else 0.0,
                                inference_s=wall,
                            )
                            info = dict(
                                **jobs[k],
                                **costs,
                                total_s=sum(costs.values()),
                                setup_s=setup,
                                warmup_s=0.0,
                                denoiser_s=sum(s["denoiser_seconds"] for s in trace),
                                c_sha256=ch,
                                w_sha256=wh,
                                w_mean=float(w.mean(dtype=float)) if w is not None else None,
                                input_digest=baseline["beauty"],
                                prediction_sha256=digest(z),
                                status="ok",
                                **stats,
                            )
                            yield info, z, trace, changed
                except (FloatingPointError, MemoryError, TimeoutError, RuntimeError) as failure:
                    raise RuntimeError(f"{tid} failed: {failure}") from failure
                assert array_hash(w) == wh
            assert ch == array_hash(c)
    assert baseline == {k: digest(a) for k, a in bundle.items()}
