"""Pre-sweep checks. Targets are discarded at load, never passed to a denoiser."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from PIL import Image

from admmdenoising.core.solver import solve
from admmdenoising.studies.sample_statistics.run import read_case

from .adapters import backend, bind, network
from .engine import Maps, conditions, digest, execute, weight
from .plan import (
    ART,
    BASE,
    CFG,
    DEV,
    LOCAL,
    OIDNS,
    PREV,
    PRIOR,
    REPORT,
    cases,
    check_run,
    immutable,
    is_pilot,
    load,
    now,
    pilot,
    read_json,
    require,
    sha256,
    write_json,
)


def package_check(m, state):
    """DPIR Set12 example with a reproducible RGB AWGN realization."""
    from .adapters import Transformed

    x = np.asarray(Image.open(BASE / "example.png").convert("RGB"), dtype="f") / 255
    y = (x + np.random.default_rng(CFG["example_seed"]).normal(0, 15 / 255, x.shape)).astype("f")
    assert x.shape == (256, 256, 3)
    den = Transformed(m, 15 / 255, state[0].get(m))
    z = den.bounded(y)
    if m == "drunet":
        import torch

        u = torch.cat([torch.from_numpy(y).permute(2, 0, 1), torch.full((1, 256, 256), 15 / 255)])
        with torch.inference_mode():
            expected = network()(u[None])[0].permute(1, 2, 0).numpy()
    else:
        from .bm3d import color

        expected = color(y, 15 / 255, stock=True)
    delta = float(abs(expected - z).max())
    assert delta < 2e-5 and np.mean((z - x) ** 2) < np.mean((y - x) ** 2), delta
    return dict(
        input=digest(y),
        output=digest(z),
        reference_max_abs=delta,
        raw_rmse=float(np.sqrt(np.mean((y - x) ** 2))),
        filtered_rmse=float(np.sqrt(np.mean((z - x) ** 2))),
    )


def synthetic(m, state, example):
    """Probe constant, impulse and other synthetic inputs and observe native bindings."""
    from admmdenoising.models.ffdnet import ColorFFDNet, load_pretrained

    result = {}
    for name in ("constant", "impulse", "hdr", "signed", "odd"):
        shape = (255, 255, 3) if name == "odd" else (256, 256, 3)
        x = np.full(shape, 0.15, "f")
        if name == "impulse":
            x[80, 100] = [1, 0.5, 0.2]
        if name == "hdr":
            x[90:105, 100:114] = [8.0, 9.0, 12.0]
        if name in ("signed", "odd"):
            x[1:10] = [-0.5, 0.05, 0.25]
        bundle = {"beauty": x, "albedo": np.full(shape, 0.3, "f"), "normal": np.zeros(shape, "f")}
        bundle["normal"][..., 2] = 1
        c = np.full(shape[:2], 15 / 255, "f") if m == "1k-spatial" else 15 / 255
        inputs = []
        dev = state[1]
        if dev:
            # Observe the actual buffer bindings so a color-only adapter cannot accidentally
            # receive normal or albedo guides.
            original = dev.SetSharedFilterImage

            def record(handle, slot, *args):
                """Record the buffer slot while forwarding the original native call."""
                inputs.append(slot.decode())
                return original(handle, slot, *args)

            dev.SetSharedFilterImage = record
        try:
            with bind(state, m, bundle, c) as (d, encoded):
                z = d(x)
                repeated = d(x)
                delta = float(np.max(np.abs(z - repeated)))
                assert z.shape == shape and np.isfinite(z).all() and delta < 1e-6, (m, name, delta)
                if dev:
                    assert inputs == (
                        ["color", "output"] + (["albedo", "normal"] if m == "oidn" else [])
                    )
                    assert np.array_equal(d.color, np.maximum(x, 0))
                result[name] = dict(
                    shape=list(shape),
                    delta=delta,
                    min=float(z.min()),
                    max=float(z.max()),
                    bound=inputs,
                    negative=float((x < 0).mean()),
                    above_white=float((x > 4).mean()),
                    clipped=float(((encoded[0] < 0) | (encoded[0] > 1)).mean())
                    if encoded
                    else None,
                    output=digest(z),
                )
        finally:
            if dev:
                dev.SetSharedFilterImage = original
    if m in ("drunet", "bm3d"):
        result["example"] = package_check(m, state)
    return result


def replay_e05(e, bundle, state, m):
    """Compare the adapter with archived E05 controls on the same noisy input."""
    from admmdenoising.studies.pooled_variance.engine import predict

    reg = read_json(PREV / "method-registry.json")
    selected = {
        v
        for k, v in reg["aliases"].items()
        if k.startswith(("e02/", "historical/", "pool/"))
        or k.endswith(("/cap", "/cap-only", "/direct"))
    }
    methods = [x for x in reg["methods"] if x["model"] == m and x["method"] in selected]
    if not methods:
        return {}
    stage = "development"
    folder = PRIOR / stage / e["case"]
    require(
        folder / "receipt.json", read_json(PREV / "development-receipts.json")["records"][e["case"]]
    )
    record = read_case(folder)
    rows = {x["method"]: x for x in record["results"]}
    checks = {}
    with np.load(folder / "arrays.npz") as archive:
        for item, z, trace, _ in predict(bundle, methods, *state):
            saved = rows[item["method"]]
            assert all(
                saved[k] == item[k]
                for k in ("prediction_sha256", "c_sha256", "w_sha256", "input_digest")
            ), item["method"]
            assert np.array_equal(archive[saved["array"]], z)
            checks[item["method"]] = digest(z)
    return checks


def check_case(m, e, state, first):
    """Validate step counts, conditioning digests and outputs for one pilot case."""
    start = perf_counter()
    bundle, _ = load(e)
    y = bundle["beauty"]
    maps = Maps(bundle)
    methods = pilot(m)
    c, _ = conditions(maps, methods[0])
    ch = digest(c) if isinstance(c, np.ndarray) else None
    data = {}
    costs = []
    folder = ART / "pilot" / m / e["case"]
    folder.mkdir(parents=True, exist_ok=True)
    for info, z, trace, _ in execute(state, bundle, methods, maps):
        key = info["method"]
        assert len(trace) == info["step"] and info["c_sha256"] == ch
        data[key] = dict(
            digest=digest(z),
            c=ch,
            w=info["w_sha256"],
            calls=len(trace),
            total_s=info["total_s"],
            d_s=info["denoiser_s"],
            negative=max(r["negative"] for r in trace),
            above_white=max(r["above_white"] or 0 for r in trace),
            clipped=max(r["clipped"] or 0 for r in trace),
        )
        costs.append(info["denoiser_s"] / len(trace))
        dest = folder / (key + ".npy")
        if dest.exists():
            assert np.array_equal(z, np.load(dest))
        else:
            tmp = dest.with_suffix(".pending.npy")
            np.save(tmp, z)
            tmp.replace(dest)
    assert len(data) == len(methods)
    direct = np.load(folder / (methods[0]["method"] + ".npy"))
    prefix = []
    first_check = []
    rho1 = []
    with bind(state, m, bundle, c) as (d, _):
        for job in methods:
            if job["step"] == 2:
                w = weight(maps, job)
                # Independently restart at x1=y using the same FP32 recurrence.
                # Check the incoming first call and a fresh 2-step solve.
                step1 = d(y)
                assert np.array_equal(direct, step1)
                first_check.append(digest(step1))
                u = y - step1
                a = w[..., None]
                z2 = d((y + a * (step1 - u)) / (np.float32(1) + a) + u)
                diff = float(np.max(abs(z2 - np.load(folder / (job["method"] + ".npy")))))
                assert diff <= 1e-6, (m, job, diff)
                prefix.append(diff)
            if job["rho"] == 1:
                err = abs(np.load(folder / (job["method"] + ".npy")) - direct)
                rho1.append([float(err.max()), float(np.sqrt(np.mean(err**2)))])
        assert len(prefix) == 11
        if m == "oidn-rgb":
            alt = {
                **bundle,
                "normal": -bundle["normal"],
                "albedo": 1 - bundle["albedo"],
                "depth": 2 * bundle["depth"],
            }
            flat = [x for x in methods if x["solver"] in ("flat", "single")]
            for r, z, _, _ in execute(state, alt, flat):
                assert r["prediction_sha256"] == data[r["method"]]["digest"]
        if m == "oidn" and first:
            try:
                with state[1].filter(bundle["albedo"][:-1], bundle["normal"]):
                    raise AssertionError("Misaligned guides were accepted")
            except ValueError:
                pass
    assert max(r[1] for r in rho1) < 1e-6, (m, rho1)
    replay = replay_e05(e, bundle, state, m) if first else {}
    return dict(
        case=e["case"],
        outputs=data,
        step1_direct_checks=len(first_check),
        k2_independent=prefix,
        scalar_unit_max_and_rms=rho1,
        prior_exact=replay,
        guide_mutation_verified=m == "oidn-rgb",
        median_call_s=float(np.median(costs)),
        conditioning_range=[float(np.min(c)), float(np.max(c))] if c is not None else None,
        seconds=perf_counter() - start,
        peak_process_bytes=psutil.Process().memory_info().peak_wset,
    )


def run(m):
    """Exercise each pilot case and bind the results to the current model plan."""
    check_run()
    plan = REPORT / "pilot" / (m + "-plan.json")
    selected = [e for e in cases(DEV) if is_pilot(e)]
    assert len(selected) == 4
    code = {
        p.name: sha256(p)
        for p in Path(__file__).parent.glob("*.py")
        if p.stem in ("plan", "bm3d", "adapters", "engine", "pilot")
    }
    h = immutable(
        plan,
        dict(
            cases=selected,
            methods=pilot(m),
            run=sha256(REPORT / "run.json"),
            code=code,
            command="python -u -m admmdenoising.studies.denoiser_transfer.pilot " + m,
        ),
    )
    dest = REPORT / "pilot" / (m + ".json")
    if dest.exists():
        assert read_json(dest)["plan"] == h
        return
    print(now(), m, "starting", flush=True)
    with backend(m) as (state, setup):
        smoke = synthetic(m, state, selected[0])
        rows = []
        for i, e in enumerate(selected):
            row = check_case(m, e, state, i == 0)
            print(
                m,
                e["case"],
                row["median_call_s"],
                row["scalar_unit_max_and_rms"],
                len(row["prior_exact"]),
                flush=True,
            )
            rows.append(row)
    immutable(
        dest, dict(plan=h, setup_s=setup, smoke=smoke, rows=rows, closed=True, finished=now())
    )


if __name__ == "__main__":
    for model in sys.argv[1:] or LOCAL:
        run(model)
