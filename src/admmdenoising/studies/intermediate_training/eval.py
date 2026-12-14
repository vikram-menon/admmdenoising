"""Stream the exact-first-call E06 inference convention into E08 case scores."""

import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch

from admmdenoising.models.ffdnet import ColorFFDNet, FFDNetDenoiser, HDRTransform
from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, forward

from .data import (
    ART,
    CFG,
    REPORT,
    RUN,
    budget,
    check,
    digest,
    entries,
    immutable,
    load,
    maps,
    now,
    read_json,
    resources,
    sha256,
    stage,
    targets,
    verify,
)
from .models import ARMS, EXPORT, PAIRS, identity, verified_pair
from .scores import score

PRED = ART / "development"


def plan():
    """Record the CPU evaluation environment and source dependencies."""
    return stage(
        "inference",
        [
            source_file(s + ".py")
            for s in (
                "e09_eval",
                "e09_models",
                "e09_scores",
                "e09_worker",
                "e03_engine",
                "e05_maps",
                "e04_methods",
                "e08_metrics",
                "ffdnet",
                "solver",
                "weights",
            )
        ],
        device="PyTorch CPU channels_last",
        threads=CFG["local_threads"],
        pairs=PAIRS,
        run_config=CFG,
        shared="Exact raw call reused as the first z for both loops; 15 calls per model/case.",
        references="Separate E08 scores after inference. No reference or target inputs to predict().",
        predictions=2160,
        trained_scores=6480,
    )


def model_pair(obj):
    """Restore the uniform and spatial networks from one training export."""
    out = {}
    for arm in ARMS:
        net = ColorFFDNet()
        net.load_state_dict(obj["state"]["model"][arm], strict=True)
        out[arm] = net.eval().to(memory_format=torch.channels_last)
    return out


def predict(bundle, models):
    """Reference-free. Retain the direct call and both actual eight-step outputs."""
    t0 = time.perf_counter()
    y = bundle["beauty"]
    raw = digest(y)
    m = Maps(bundle, need_pool=False)
    w = {"scalar": m.weight("scalar", 1.0, 0.0), "firefly": m.weight("firefly", 1.0, 0.9)}
    c = {a: m.conditioning(a, 15)[0] for a in ARMS}
    map_seconds = time.perf_counter() - t0
    expected_w, expected_c = maps(bundle)
    check(
        np.array_equal(expected_w, w["firefly"])
        and np.array_equal(expected_c, c["spatial"])
        and c["uniform"] == 15 / 255
        and float(w["scalar"].min()) == float(w["scalar"].max()) == 1.0,
        "C/W mismatch",
    )
    images, details, scalar = {}, {}, {}
    for arm, net in models.items():
        times = time.perf_counter()
        # Expand the uniform level for hashing so both arms have a digest over the same pixel grid.
        pattern = np.full((256, 256), c[arm], dtype="f") if arm == "uniform" else c[arm]
        ch = digest(pattern)
        enc = []

        def hook(module, args, output):
            """Capture the encoded network output before the HDR adapter decodes it."""
            enc[:] = [output.detach().numpy()]

        with ExitStack() as stack, np.errstate(over="raise", invalid="raise", divide="raise"):
            stack.callback(net.register_forward_hook(hook).remove)
            denoise = FFDNetDenoiser(net, HDRTransform(0.12, 4.0), c[arm])
            setup = time.perf_counter() - times
            direct, first = forward(denoise, y, enc)
            for solver in CFG["solvers"]:
                if solver == "single":
                    z, trace = (
                        direct,
                        [dict(first, step=1, solver_seconds=first["denoiser_seconds"])],
                    )
                else:
                    ((_, z, trace),) = continuation(y, direct, first, w[solver], [8], denoise, enc)
                check(
                    z.shape == (256, 256, 3)
                    and z.dtype == np.float32
                    and np.isfinite(z).all()
                    and z.min() >= 0
                    and z.max() <= 4.00001,
                    (arm, solver),
                )
                key = arm + "-" + solver
                images[key] = z
                details[key] = dict(
                    conditioning=arm,
                    solver=solver,
                    step=len(trace),
                    sigma_255=15,
                    rho=None if solver == "single" else 1.0,
                    alpha_W=0.9 if solver == "firefly" else 0.0,
                    alpha_C=0.9 if arm == "spatial" else 0.0,
                    c_sha256=ch,
                    input_digest=raw,
                    w_sha256=digest(w[solver]) if solver in w else None,
                    prediction_sha256=digest(z),
                    solver_s=trace[-1]["solver_seconds"],
                    denoiser_s=sum(v["denoiser_seconds"] for v in trace),
                    setup_s=setup,
                    map_s=map_seconds,
                    trace=trace,
                    output_min=float(z.min()),
                    output_max=float(z.max()),
                    over_white=int((z.max(-1) > 4).sum()),
                )
                if solver == "scalar":
                    d = z.astype(float) - direct
                    scalar[arm] = dict(
                        rgb_max=float(np.abs(d).max()), rgb_rms=float(np.sqrt(np.mean(d * d)))
                    )
                    check(
                        all(v <= CFG["scalar_tolerance"][k] for k, v in scalar[arm].items()), scalar
                    )
        check(digest(pattern) == ch and digest(y) == raw, "Input mutated")
    return images, details, scalar


def read_case(tag, e, plan_hash, ckpt, arrays=False):
    """Check receipt and checkpoint identity before accepting a cached prediction."""
    d = PRED / tag / e["case"]
    receipt = read_json(d / "receipt.json")
    check(
        receipt["inference"] == plan_hash
        and receipt["checkpoint"] == ckpt
        and receipt["pair"] == tag,
        d,
    )
    verify(d / "case.json", receipt["record_sha256"])
    rec = read_json(d / "case.json")
    names = {a + "-" + m for a in ARMS for m in CFG["solvers"]}
    check(
        rec["entry"] == e
        and set(rec["predictions"]) == names
        and len(rec["scores"]) == 18
        and {(r["key"], r["reference"]) for r in rec["scores"]}
        == {(k, t) for k in names for t in CFG["references"]},
        d,
    )
    verify(d / "predictions.npz", rec["archive_sha256"])
    data = {}
    if arrays:
        with np.load(d / "predictions.npz", allow_pickle=False) as z:
            check(set(z.files) == names, d)
            for name, m in rec["predictions"].items():
                a = z[name]
                check(
                    a.dtype == np.float32
                    and a.shape == (256, 256, 3)
                    and digest(a) == m["prediction_sha256"]
                    and np.isfinite(a).all(),
                    d,
                )
                data[name] = a
    return rec, data, receipt


def compute_case(tag, models, ckpt, e, plan_hash):
    """Generate missing case outputs and validate them through the same resume path."""
    d = PRED / tag / e["case"]
    if not (d / "receipt.json").exists():
        t0 = time.perf_counter()
        bundle = load(e, "dev-v2")
        t1 = time.perf_counter()
        images, meta, identity_checks = predict(bundle, models)
        t2 = time.perf_counter()
        refs = targets(e, "dev-v2")
        rows, sec = score(images, bundle["beauty"], refs)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "predictions.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                check(all(np.array_equal(z[k], v) for k, v in images.items()), p)
        else:
            tmp = p.with_suffix(".pending.npz")
            np.savez(tmp, **images)
            tmp.replace(p)
        record = dict(
            entry=e,
            predictions=meta,
            scores=rows,
            identity=identity_checks,
            target_sha256={k: digest(v) for k, v in refs.items()},
            archive_sha256=sha256(p),
        )
        h = immutable(d / "case.json", record)
        immutable(
            d / "receipt.json",
            dict(
                pair=tag,
                checkpoint=ckpt,
                inference=plan_hash,
                record_sha256=h,
                read_s=t1 - t0,
                predict_s=t2 - t1,
                score_s=sec,
                elapsed=time.perf_counter() - t0,
                utc=now(),
            ),
        )
    return read_case(tag, e, plan_hash, ckpt, True)


def process(tag, dev, hash_plan):
    """Evaluate a model pair on development cases and retain pilot timing evidence."""
    d = PRED / tag
    obj, info = verified_pair(tag)
    models = model_pair(obj)
    done, elapsed = {}, 0.0
    for i, e in enumerate(dev):
        if i % 10 == 0:
            print(tag, i, "elapsed", round(elapsed, 2), budget(), flush=True)
        rec, arr, r = compute_case(tag, models, info["sha256"], e, hash_plan)
        done[e["case"]] = sha256(d / e["case"] / "receipt.json")
        elapsed += r["elapsed"]
        if i == 0 and tag == PAIRS[0] and not (REPORT / "evaluation-pilot.json").exists():
            # Simulate reopening the completed case after an interrupted evaluation.
            second, restored, receipt = compute_case(tag, models, info["sha256"], e, hash_plan)
            check(
                rec == second
                and r == receipt
                and all(np.array_equal(v, restored[k]) for k, v in arr.items()),
                "Resume",
            )
            immutable(
                REPORT / "evaluation-pilot.json",
                dict(
                    receipt=r,
                    scalar=rec["identity"],
                    resumed_exact=True,
                    projected_s=r["elapsed"] * 360,
                    **budget(),
                ),
            )
    progress = dict(seconds=elapsed, receipts=done, checkpoint=info["sha256"], inference=hash_plan)
    immutable(REPORT / (tag + ".json"), progress)
    print("Verified", tag, len(done), resources(), flush=True)


def main(action):
    """Process available model exports or wait for them in streaming mode."""
    torch.set_num_threads(CFG["local_threads"])
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    dev = entries("dev-v2")
    h = plan()
    check(len(dev) == 60 and (action in PAIRS or action in ("ready", "stream")), "Evaluation scope")
    for tag in [action] if action in PAIRS else PAIRS:
        export = EXPORT / (tag + "-1000.json")
        if not export.exists() and action == "ready":
            break
        if action == "stream" and not export.exists():
            print("Waiting for verified local pair", tag, now(), flush=True)
            while not export.exists():
                budget()
                time.sleep(5)
        process(tag, dev, h)


if __name__ == "__main__":
    main(sys.argv[1])
