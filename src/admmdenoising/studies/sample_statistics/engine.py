"""E03 case executor. Cache the exact raw call and continue from (y, d, y-d)."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.core.solver import Iteration, _rms, data_update
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform

from .design import condition, design
from .maps import estimator_weights, low_spp, response, verify


def digest(array):
    """Identify arrays by contiguous pixel bytes so identical outputs can share storage."""
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def forward(denoise, image, encoded):
    """Time one denoiser call and reject malformed or nonfinite output before continuing."""
    if not np.isfinite(image).all():
        raise FloatingPointError("Invalid input")
    out, sec = timed(lambda: denoise(image))
    if out.dtype != np.float32 or out.shape != image.shape or not np.isfinite(out).all():
        raise FloatingPointError("Invalid output")
    return out, dict(
        denoiser_seconds=sec,
        negative=float((image < 0).mean()),
        above_white=None if encoded is None else float((image > 4).mean()),
        clipped=None if encoded is None else float(((encoded[0] < 0) | (encoded[0] > 1)).mean()),
    )


def continuation(raw, d, first, w, steps, denoise, encoded=None):
    """Continue ADMM from the first direct prediction and yield requested later steps.

    The caller supplies the raw observation, the first output d, its diagnostics and one fixed
    spatial penalty w. The first call must use the same denoiser and conditioning as the
    remaining steps. Each yield contains the step, linear prediction and trace through that
    step.
    """
    start = perf_counter()
    # The shared first prediction d already completes step one. Reconstruct the scaled dual y - d
    # so every branch can resume at step two.
    x, z, u = raw, d, raw - d
    weight = w[..., None]
    denom = np.float32(1) + weight
    primal = _rms(u)
    state = Iteration(primal, _rms(weight * (d.astype(float) - raw)), 0.0, primal, primal)
    trace = [{**first, **asdict(state), "step": 1}]
    trace[0]["solver_seconds"] = first["denoiser_seconds"] + perf_counter() - start
    for step in range(2, max(steps) + 1):
        nx = data_update(raw, weight, z, u, denom)
        nz, measured = forward(denoise, nx + u, encoded)
        p = nx - nz
        nu = u + p
        if not np.isfinite(nu).all():
            raise FloatingPointError("Invalid dual state")
        delta = nz.astype(float) - z
        primal = _rms(p)
        state = Iteration(
            primal, _rms(weight * delta), _rms(nx.astype(float) - x), _rms(delta), primal
        )
        x, z, u = nx, nz, nu
        trace.append(
            {
                **measured,
                **asdict(state),
                "step": step,
                "solver_seconds": first["denoiser_seconds"] + perf_counter() - start,
            }
        )
        if step in steps:
            yield step, z, trace.copy()
            # Exclude time the caller spent scoring or saving this snapshot. Preserve all solver
            # time accumulated up to the yield.
            start = perf_counter() - (trace[-1]["solver_seconds"] - first["denoiser_seconds"])


class Arrays:
    """Keep one copy per array, with human-readable alias keys in the case record."""

    def __init__(self):
        """Keep physical arrays and their human-readable aliases in separate indexes."""
        self.values, self.aliases = {}, {}

    def put(self, key, value):
        """Index the array by content and check that aliases never change value."""
        h = digest(value)
        name = h[:24]
        if name in self.values:
            assert (
                np.array_equal(self.values[name], value) and self.values[name].dtype == value.dtype
            )
        if key in self.aliases:
            assert self.aliases[key] == name
        self.values[name] = value
        self.aliases[key] = name
        return name

    def include(self, prefix, data):
        """Register each named array under the current method prefix."""
        for key, value in data.items():
            self.put(prefix + key, value)


def adapters(stack, model, models, oidn, bundle, sigma, transform):
    """Bind either the guided filter or FFDNet and capture pre-clipping output."""
    if model == "oidn":
        return stack.enter_context(oidn.filter(bundle["albedo"], bundle["normal"])), None
    encoded = []

    def hook(module, args, output):
        """Keep only the latest network output for clipping diagnostics."""
        encoded[:] = [output.detach().numpy()]

    stack.callback(models[model].register_forward_hook(hook).remove)
    return FFDNetDenoiser(models[model], transform, sigma), encoded


def groups(plan, split, chosen):
    """Group trajectories that can share an identical first denoising call."""
    grouped = defaultdict(list)
    for job in design(plan, split, chosen):
        section, sid, control, c, w, k, src = job
        model, _, rho, sigma = plan["estimators"]["settings"][sid]
        grouped[model, c, sigma].append(job)
    return grouped


def run_case(bundle, plan, split, chosen, models, oidn, *, oracle_targets=None, pilot=False):
    """All deployable map creation receives just the observation and its own direct call."""
    cfg, est = plan["config"], plan["estimators"]
    arrays, oracle = Arrays(), Arrays()
    y = bundle["beauty"]
    fixed = plan["settings"]["ffdnet"]["fixed"]
    transform = HDRTransform(0.12, 4.0)
    scores, raw, extra, checks, times = low_spp(bundle, fixed, est["sparse_percent"])
    for prefix, data in (("score/", scores), ("raw/", raw), ("aux/", extra)):
        arrays.include(prefix, data)
    f = scores["firefly"]
    data = dict(
        rows=[],
        traces={},
        conditioning={},
        checks=checks,
        split_checks={},
        actual_calls=0,
        auxiliary_calls=0,
        score_times=times,
        parity=[],
    )
    od = dict(rows=[], traces={}, actual_calls=0)
    grouped = groups(plan, split, chosen)
    for (model, c, sigma), jobs in grouped.items():
        start = perf_counter()
        noise, cstats = condition(f, c, sigma)
        ctime = perf_counter() - start
        g = f"{model}/{c}"
        if noise is not None:
            arrays.put(
                "C/" + g, np.full(f.shape, noise, np.float32) if np.ndim(noise) == 0 else noise
            )
        with ExitStack() as stack:
            (denoise, encoded), setup = timed(
                lambda: adapters(stack, model, models, oidn, bundle, noise, transform)
            )
            d, first = forward(denoise, y, encoded)
            did = arrays.put("D/" + g, d)
            data["actual_calls"] += 1
            data["conditioning"][g] = {
                **cstats,
                "setup": setup,
                "construction": ctime,
                "direct": did,
                **first,
            }
            # Only the designated full-image C produces auxiliary predictions.
            is_est = any(job[0] == "estimators" for job in jobs)
            score_time = dict(times)
            if is_est:
                ms, mr, mx, split_check, mt = response(
                    bundle["samples"],
                    y,
                    d,
                    model,
                    models.get(model),
                    transform,
                    sigma,
                    oidn,
                    f,
                    est["split_seed"],
                )
                for prefix, obj in (("score/", ms), ("raw/", mr), ("aux/", mx)):
                    arrays.include(prefix + model + "/", obj)
                data["auxiliary_calls"] += 2
                data["split_checks"][model] = split_check
                data["score_times"][model] = mt
                score_time.update(mt)
            weights, oracle_bank = {}, {}
            requests = defaultdict(list)
            bank = {}
            for section, sid, control, cc, w, k, source in jobs:
                _, budget, rho, _ = est["settings"][sid]
                row = dict(
                    setting=sid,
                    control=control,
                    conditioning=c,
                    section=section,
                    penalty=w,
                    step=k,
                    map_reference=source,
                    model=model,
                    group=g,
                    direct=did,
                )
                if w == "direct":
                    row.update(
                        pid=did,
                        wid=None,
                        score=None,
                        weight_seconds=0.0,
                        solver_seconds=first["denoiser_seconds"],
                        denoiser_seconds=first["denoiser_seconds"],
                        map_seconds=0.0,
                        uses_reference=False,
                    )
                    (od if source else data)["rows"].append(row)
                    continue
                if rho not in weights:
                    if is_est:
                        weights[rho] = estimator_weights({**scores, **ms}, {**raw, **mr}, rho, est)
                    else:
                        weights[rho] = {}
                if w.startswith("shuffle-") and w not in weights[rho]:
                    from admmdenoising.core.weights import shuffle_map

                    hist = penalty_map(f, rho, 0.9)
                    wt, sec = timed(lambda: shuffle_map(hist, int(w.split("-")[-1])))
                    verify(wt, rho, hist)
                    weights[rho][w] = wt, "firefly", sec
                if w not in weights[rho] and not source:
                    alpha = 0 if w == "scalar" else 0.9 if w == "firefly" else float(w[1:])
                    wt, sec = timed(lambda: penalty_map(f, rho, alpha))
                    verify(wt, rho)
                    weights[rho][w] = wt, "firefly" if alpha else None, sec
                ref = bool(source and w not in weights[rho])
                if ref:
                    from .oracle import oracle_maps

                    if (source, rho) not in oracle_bank:
                        oa, ow = oracle_maps(
                            y,
                            d,
                            oracle_targets[source],
                            rho,
                            weights[rho]["firefly"][0],
                            cfg["oracle"]["seeds"],
                        )
                        oracle.include(f"{model}/{source}/", oa)
                        oracle_bank[source, rho] = ow
                    wt, sk, sec = oracle_bank[source, rho][w]
                else:
                    wt, sk, sec = weights[rho][w]
                wid = (oracle if ref else arrays).put(f"W/{sid}/{source if ref else 'low'}/{w}", wt)
                map_time = score_time.get(sk, 0.0)
                if (
                    sk
                    in (
                        "firefly",
                        "pooled-relative",
                        "variance",
                        "variance-firefly",
                        "firefly-times-disagreement",
                    )
                    or (sk and sk.startswith("sparse-"))
                    or w.startswith("rank-")
                ):
                    map_time += times["historical"]
                row.update(
                    wid=wid, score=sk, weight_seconds=sec, map_seconds=map_time, uses_reference=ref
                )
                bank[ref, wid] = wt
                requests[ref, wid].append(row)
            for (ref, wid), rows in requests.items():
                output, store = (od, oracle) if ref else (data, arrays)
                steps = {r["step"] for r in rows}
                tid = f"{g}/{wid}"
                for k, image, trace in continuation(
                    y, d, first, bank[ref, wid], steps, denoise, encoded
                ):
                    pid = store.put(f"Z/{tid}/{k}", image)
                    if k == max(steps):
                        output["traces"][tid] = trace
                        output["actual_calls"] += k - 1
                    for r in rows:
                        if r["step"] == k:
                            r.update(
                                pid=pid,
                                tid=tid,
                                solver_seconds=trace[-1]["solver_seconds"],
                                denoiser_seconds=sum(v["denoiser_seconds"] for v in trace),
                            )
                            output["rows"].append(r)
                            if (
                                pilot
                                and r["section"] == "estimators"
                                and r["control"] in ("scalar", "firefly")
                            ):
                                from admmdenoising.core.solver import solve

                                original = solve(y, bank[ref, wid], denoise, k).image
                                diff = image.astype(float) - original
                                rms = _rms(diff)
                                if rms > cfg["archive_rmse_atol"]:
                                    raise ValueError(f"Step-one reuse drift {r}: {rms}")
                                data["parity"].append(
                                    dict(
                                        setting=r["setting"],
                                        control=r["control"],
                                        calls=k,
                                        max_abs=float(np.abs(diff).max()),
                                        rms=rms,
                                    )
                                )
            if digest(d)[:24] != did:
                raise ValueError("Direct prediction changed")
    for store, output in ((arrays, data), (oracle, od)):
        output["aliases"] = store.aliases
    return (data, arrays.values), (od, oracle.values)
