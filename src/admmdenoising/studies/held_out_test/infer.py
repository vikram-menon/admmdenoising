"""E10 local quality jobs. The E06 executor receives low-spp observations only."""

import os
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path as P

import numpy as np
import torch

from admmdenoising.models.ffdnet import ColorFFDNet
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import archive_run_id, source_file
from admmdenoising.studies.denoiser_transfer.adapters import session
from admmdenoising.studies.denoiser_transfer.engine import execute
from admmdenoising.studies.intermediate_training.worker import tree_hash
from admmdenoising.studies.iteration_count.directml import DirectMLStack
from admmdenoising.studies.pooled_variance.device import dxgi_names
from admmdenoising.studies.pooled_variance.maps import Maps

from .data import (
    ART,
    AUDIT,
    E09_RECORDS,
    LIMIT,
    REP,
    RUNFILE,
    SEEDS,
    TEST,
    V6,
    C,
    Reader,
    check,
    checked,
    digest,
    hashes,
    now,
    read,
    rows,
    run,
    sha256,
    state,
    write,
)

STAGES = ("core", "direct", "trained", "remaining")
REG = REP / "method-registry.json"
SOURCES = [
    source_file(n + ".py")
    for n in (
        "e10_data",
        "e10_infer",
        "e10_select",
        "e06_adapters",
        "e06_engine",
        "e06_bm",
        "e05_maps",
        "e05_data",
        "e09_worker",
        "e03_engine",
        "e04_methods",
        "ffdnet",
        "followup_e02_directml",
        "weights",
        "oidn",
        "solver",
    )
]
TOL = read(P("configs/protocols/rendering_cost.json"))["tolerances"]


def stage_of(m):
    """Assign a method to its execution stage by backend and call count."""
    if m["model"] == "optix":
        return "optix"
    if "model_sha256" in m:
        return "trained"
    if m["alias"].startswith("e02/"):
        return "remaining"
    if m["model"] in ("none", "frozen", "oidn"):
        return "core"
    return "direct" if m["step"] == 1 else "remaining"


def methods(stage):
    """Select the registered configurations owned by a stage."""
    return [m for m in read(REG) if stage_of(m) == stage]


def engine(stage, stack, spec):
    """Open the models and device resources needed for a single inference stage."""
    b = read(V6 / "run.json")["backend"]
    assert dxgi_names() == b["gpu"]["dxgi"]
    models = {}
    dev = None
    idx = b["gpu"]["adapter"]
    torch.set_num_threads(4 if stage == "trained" else (1 if stage == "direct" else 8))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if stage == "trained":
        for m in read(E09_RECORDS / "model-registry.json")["models"]:
            path = P(m["checkpoint"])
            check(path, m["checkpoint_sha256"])
            obj = torch.load(path, weights_only=True, map_location="cpu")
            seed = m["training_seed"]
            assert obj["update"] == 1000 and seed in SEEDS
            assert (
                obj["provenance"]["training_seed"] == seed
                and obj["provenance"]["distribution"] == m["distribution"]
            )
            # Each checkpoint contains two conditioning arms. Check the chosen state's digest as
            # well as the enclosing checkpoint.
            weights = obj["state"]["model"][m["conditioning"]]
            assert tree_hash(weights) == m["model_sha256"]
            net = ColorFFDNet()
            net.load_state_dict(weights, strict=True)
            models[m["id"]] = net.eval().to(memory_format=torch.channels_last)
        assert len(models) == 12
    else:
        for k in sorted({m["model"] for m in spec}):
            if k == "oidn":
                dev = stack.enter_context(OIDN(b["assets"]["oidn"]["path"], 8))
                assert dev.version == 20303
            elif k in b["directml"]["exports"]:
                g = b["directml"]["exports"][k]
                check(g["path"], g["sha256"])
                net = ColorFFDNet().eval()
                net.model = DirectMLStack(net.model, session(g["path"], idx))
                models[k] = net
            elif k == "drunet":
                g = P("artifacts/training/followups/E06") / archive_run_id(V6) / "drunet.onnx"
                check(g, read(g.with_suffix(".json"))["sha256"])
                models[k] = session(g, idx)
            elif k == "bm3d":
                import bm3d
            else:
                assert k == "none"
    return models, dev


def predict(resources, bundle, spec):
    """Strict schema. No index, label, target, file paths or quality metrics in inference."""
    assert set(bundle) == {"beauty", "samples", "normal", "albedo", "depth", "valid"}
    assert all(m["uses_reference"] is False for m in spec)
    digests = {k: digest(v) for k, v in bundle.items()}
    maps = Maps(bundle, need_pool=any(m["solver"] == "pooled" for m in spec))
    info, images = {}, {}
    with torch.no_grad():
        for rec, z, trace, _ in execute(resources, bundle, spec, maps):
            k = rec["method"]
            assert k not in images and digest(z) == rec["prediction_sha256"]
            assert rec["input_digest"] == digests["beauty"] and len(trace) == rec["step"]
            if rec["conditioning"] == "spatial":
                assert rec["c_sha256"] == digest(maps.conditioning("spatial", 15)[0])
            if rec["rho"] is not None:
                assert abs(rec["w_mean"] - rec["rho"]) <= TOL["weight_mean_abs"]
            assert np.isfinite(z).all()
            images[k] = z
            info[k] = dict(
                **rec,
                trace=trace,
                above_white_pixels=int((z.max(-1) > 4).sum()),
                output_min=float(z.min()),
                output_max=float(z.max()),
                guide_digest=digests["normal"] + ":" + digests["albedo"]
                if rec["guides"] != "none"
                else None,
            )
    assert set(images) == {m["method"] for m in spec}
    assert digests == {k: digest(v) for k, v in bundle.items()}
    return images, info, digests


def save(path, images):
    """Check the staged array bundle before publishing it."""
    tmp = path.with_suffix(".pending.npz")
    np.savez(tmp, **images)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            assert set(old) == set(images) and all(
                np.array_equal(old[k], v) for k, v in images.items()
            )
        tmp.unlink()
    else:
        tmp.replace(path)


def accept(root, e, stage, plan_hash):
    """Validate a case receipt and return its arrays, metadata and source path."""
    folder = root / stage / e["case"]
    r = read(folder / "receipt.json")
    assert r["stage"] == stage and r["case"] == e and r["plan"] == plan_hash
    path = folder / "linear.npz"
    check(path, r["sha256"])
    with np.load(path, allow_pickle=False) as z:
        arrays = dict(z)
    assert set(r["predictions"]) == set(arrays) == {m["method"] for m in methods(stage)}
    for k, x in arrays.items():
        assert digest(x) == r["predictions"][k]["prediction_sha256"] and np.isfinite(x).all()
        assert x.dtype == np.float32 and x.shape == (256, 256, 3)
    return arrays, r, path


def cell(root, e, stage, plan_hash, data, resources, spec):
    """Reuse an accepted observation or infer and save all its assigned methods."""
    folder = root / stage / e["case"]
    file = folder / "receipt.json"
    if not file.exists():
        t = time.perf_counter()
        b = data.load(e)
        tick = time.perf_counter()
        images, predictions, inputs = predict(resources, b, spec)
        dur = time.perf_counter() - tick
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "linear.npz"
        save(path, images)
        write(
            file,
            dict(
                stage=stage,
                case=e,
                plan=plan_hash,
                inputs=inputs,
                predictions=predictions,
                sha256=sha256(path),
                infer_s=dur,
                elapsed_s=time.perf_counter() - t,
                utc=now(),
            ),
        )
    return accept(root, e, stage, plan_hash)


def main(split, stage, action="run"):
    """Run or validate one split and stage, enforcing its prerequisites."""
    assert stage in STAGES and split in (AUDIT, TEST)
    assert time.time() < LIMIT
    data = Reader(split)
    checked(run()["dependencies"])
    spec = methods(stage)
    root = ART / split
    out = REP / split
    if stage != "core":
        assert (out / "core-complete.json").is_file()
    policy = dict(
        run_sha256=sha256(RUNFILE),
        split=split,
        lock=data.lock,
        code=hashes(SOURCES + [REG]),
        methods=spec,
        expected=len(spec) * 120,
        inputs="Only E05 low-spp bundle. E06 shared exact first step.",
    )
    plan = out / (stage + "-plan.json")
    if not plan.exists():
        write(plan, dict(policy=policy, command=sys.orig_argv, **state()))
    assert read(plan)["policy"] == policy
    plan_hash = sha256(plan)
    cases = data.cases
    if action == "smoke":
        cases = [cases[0], cases[3]]
    parity = (
        {(r["case"], r["method"]): r for r in rows(REP / "audit-parity-index.csv.gz")}
        if split == AUDIT
        else {}
    )
    clocks = []
    stats = {}
    pilot = []
    checks = 0
    with ExitStack() as stack:
        resources = engine(stage, stack, spec)
        for i, e in enumerate(cases):
            assert time.time() < LIMIT
            t = time.perf_counter()
            arrays, r, path = cell(root, e, stage, plan_hash, data, resources, spec)
            stats[e["case"]] = sha256(path.parent / "receipt.json")
            if split == AUDIT and stage != "trained":
                for name, x in arrays.items():
                    prev = parity[e["case"], name]
                    p = r["predictions"][name]
                    assert p["input_digest"] == prev["input_digest"]
                    assert all((p[k] or "") == prev[k] for k in ("w_sha256", "c_sha256"))
                    if prev["prediction_sha256"] != digest(x):
                        with np.load(prev["prediction"], allow_pickle=False) as old:
                            rms = float(np.mean((old[prev["array"]].astype(float) - x) ** 2) ** 0.5)
                        assert rms <= TOL["historical_rgb_rms"], (e["case"], name, rms)
                    else:
                        rms = 0.0
                    checks += 1
                    if rms > 0:
                        pilot.append(dict(case=e["case"], method=name, historical_rms=rms))
            if i == 0 and split == AUDIT:
                # Reopen a full receipt, then replay without cached tensors or solver state.
                saved, old, _ = cell(root, e, stage, plan_hash, data, resources, spec)
                second, _, hashes2 = predict(resources, data.load(e), spec)
                assert hashes2 == old["inputs"] and old == r
                diffs = {
                    k: float(np.mean((saved[k].astype(float) - second[k]) ** 2) ** 0.5)
                    for k in saved
                }
                assert max(diffs.values()) <= TOL["repeat_rms"], diffs
                write(
                    out / (stage + "-resume.json"),
                    dict(case=e["case"], repeat_rms=diffs, loaded=True),
                )
            clocks.append(r["elapsed_s"])
            if i in (0, 3) or (i + 1) % 10 == 0 or i == len(cases) - 1:
                q = dict(
                    stage=stage,
                    done=i + 1,
                    median=float(np.median(clocks)),
                    estimated_remaining_s=(120 - i - 1) * float(np.mean(clocks)),
                    last_case_wall_s=time.perf_counter() - t,
                    **state(),
                )
                write(root / (stage + "-progress.json"), q, True)
                print(q, flush=True)
    if len(cases) == 120:
        write(
            out / (stage + "-complete.json"),
            dict(
                plan=plan_hash,
                receipts=stats,
                comparisons=checks,
                differences=pilot,
                n=120 * len(spec),
                compute_s=sum(clocks),
                threads=torch.get_num_threads(),
                **state(),
            ),
        )
        print("Completed", stage, len(spec) * 120, "prior discrepancies", len(pilot), flush=True)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception:
        if sys.argv[1] in (AUDIT, TEST):
            write(
                ART / "errors" / f"local-{time.time_ns()}.json",
                dict(command=sys.orig_argv, trace=traceback.format_exc(), **state()),
            )
        raise
