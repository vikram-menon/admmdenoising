"""Verify pre-audit pilot and freeze the same-day timing, sampling and scoring contract."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from admmdenoising.paths import source_file

from .plan import (
    ART,
    OUT,
    ROOT,
    STOP,
    C,
    checkpoint,
    digest,
    filename,
    immutable,
    now,
    read_json,
    require,
    sha256,
    write_json,
)


def pilot_check():
    """Verify the pilot measurements against the planned device and session."""
    receipt = read_json(OUT / "pilot-receipt.json")
    path = ART / "exports" / receipt["file"]
    require(path, receipt["sha256"])
    spec = read_json(OUT / "design.json")
    with np.load(path, allow_pickle=False) as f:
        pilot = json.loads(f["record"].tobytes())
        tol = C["tolerances"]
        flags = {}
        for pid, layouts in pilot["historical"].items():
            for spp in (8, 32):
                tag = f"{pid}-{spp}"
                detail = layouts[str(spp)]
                src = ROOT.parent / "held_out" / pid / filename(spp, 1)
                require(src, spec["pilot"][pid]["samples"][str(spp)]["sha256"])
                with np.load(src, allow_pickle=False) as orig:
                    errors = {
                        k: float(np.sqrt(np.mean((orig[k].astype(float) - f[tag + "-" + k]) ** 2)))
                        for k in ("beauty", "normal", "albedo", "depth")
                    }
                    sample_match = detail["sample_hash"] == digest(orig["samples"])
                flags[tag] = dict(
                    rms=errors,
                    bitwise_samples=sample_match,
                    maps=detail["errors"],
                    step1=detail["first"],
                    plain_rms=detail["plain_rms"],
                )
                print(tag, errors, sample_match, flush=True)
                assert errors["beauty"] <= tol["historical_rgb_rms"]
                assert max(errors.values()) <= tol["guide_rms"]
                assert max(detail["errors"].values()) <= tol["pilot_map_abs"]
                assert max(detail["first"].values()) <= tol["first_rms"]
                assert detail["identical"]
    assert len(flags) == 4 and len(pilot["adapter"]) == 6
    assert all(v["ok"] for v in pilot["adapter"].values())
    hw = pilot["hardware"]
    assert hw["design"] == sha256(OUT / "design.json")
    assert (
        hw["torch_models"] == ["1k-spatial", "drunet", "frozen"] and hw["variant"] == "cuda_ad_rgb"
    )
    assert hw["optix"] == read_json(OUT / "session.json")["setup"]["optix"]
    assert hw["oidn"] == read_json(OUT / "session.json")["setup"]["oidn_lib"]
    immutable(OUT / "hardware.json", hw)
    immutable(OUT / "pilot.json", pilot)
    immutable(OUT / "parity.json", dict(historical=flags, device=pilot["adapter"], tolerances=tol))
    return pilot, spec


def project(pilot, spec):
    """Estimate scheduled runtime and resource use from the pilot costs."""
    cost = {}
    vols = {k: x["timing"]["total_s"] for k, x in pilot["volume"].items()}
    duration = {}
    for k, m in spec["methods"].items():
        t = [p[str(m["spp"])]["cost"][k] for p in pilot["historical"].values()]
        s = float(np.mean([v["total_s"] for v in t]))
        spp = m["spp"]
        # Use direct volume timings where available. Estimate missing points from the corresponding
        # acquisition path and measured surface cost.
        if k in vols:
            v = vols[k]
        elif m["mode"] == "stack":
            v = vols[f"matched/frozen/k8/firefly@{spp}"] + s
        else:
            v = vols[f"raw@{min(spp, 64)}"] * max(1, spp // 64) + s
        cost[k] = dict(surface_seconds=s, volume_seconds=v)
    for block in spec["blocks"]:
        idx = "volume_seconds" if block["parent"] == "media-haze" else "surface_seconds"
        # Nine actual repetitions and three warmups per point per scene.
        duration[block["id"]] = round(
            12 * sum(cost[k][idx] for k in {r[0] for r in block["jobs"]}), 3
        )
    total = sum(duration.values())
    bm = sum(t for k, t in duration.items() if "-bm3d-" in k)
    vol = sum(t for k, t in duration.items() if k.endswith("media-haze"))
    # Allow for JIT, per-stage launches, receipt checks, transfers, scoring and closeout.
    seconds = total * 1.20 + 60 * 14 + 1200
    return dict(
        block_seconds=duration,
        per_run=cost,
        warm_and_measured_s=total,
        bm3d_s=bm,
        volume_s=vol,
        remaining_forecast_s=seconds,
        quoted_units_per_hour=1.32,
        forecast_additional_units=1.32 * seconds / 3600,
        local_gib=4,
        remote_gib=6,
        forecast_basis="2 pilots + haze probe, 20% margin, 14 s/block, 20 min closeout",
    )


def freeze():
    """Seal measurement settings and hardware before accepting any audit block."""
    pilot, spec = pilot_check()
    forecast = project(pilot, spec)
    print({k: v for k, v in forecast.items() if not isinstance(v, dict)}, checkpoint())
    lock = OUT / "execution-plan.json"
    if not lock.exists():
        assert not list((OUT / "receipts").glob("*.json"))
        meta = read_json(OUT / "session.json")
        plan = dict(
            id=C["id"],
            utc=now(),
            resource_check=checkpoint(),
            work_end_epoch=STOP.timestamp(),
            hardware=pilot["hardware"],
            session=meta["endpoint"],
            config=C,
            forecast=forecast,
            worker_sha256=sha256(source_file("e07_worker.py")),
            design_sha256=sha256(OUT / "design.json"),
            pilot_sha256=sha256(OUT / "pilot.json"),
            run_sha256=sha256(OUT / "run.json"),
            methods=spec["methods"],
            seeds=spec["draws"],
            expected=read_json(OUT / "run.json")["expected"],
            use_aov_for_model=["1k-spatial"],
            rationale="Spatial conditioning uses the identical guide-bearing renderer in all three arms. Uniform K8 pairs use the same beauty-only individual draws. Native standalone and guided OptiX K2 use the corresponding batched draws. Full linear outputs from timed repeat 1, verify 2 and 3.",
            per_block="Random parent within each ordered stage. Three round-wise shuffles of method, spp and seed. Each point warmed three times per parent. 64 spp maximum per native call, accumulate high budgets in float64.",
            budget_rule="Compare mean linear RGB RMSE and measured time to each named anchor, also record per-parent fits. No interpolation or cross-spp q. Only count speed at met error. First-call identical-input controls have no standalone timing.",
            fixed_statistics="Bootstrap paired parents with replacement using PCG64, percentile 2.5 and 97.5. Average 3 render seeds per setting and spp, average both spp for within-model pairs. Report explicit coverage. A/B mean first then A and B separately. Luminance dim <=p25, highlights >=p99.",
            cutoffs="No extra spp, selection or new method. Stop at work_end_epoch. Retry comparisons on same host, verify every export. No pooling hosts.",
            files={
                p.as_posix(): sha256(p)
                for p in [
                    source_file("e07_plan.py"),
                    source_file("e07_worker.py"),
                    source_file("e07_lock.py"),
                    source_file("e07_queue.py"),
                    Path("scripts/colab_e07.py"),
                    Path("scripts/e07_setup.py"),
                ]
            },
        )
        write_json(lock, plan)
        immutable(OUT / "execution-plan-sha256.json", dict(sha256=sha256(lock), verified=now()))
    else:
        require(lock, read_json(OUT / "execution-plan-sha256.json")["sha256"])
        assert read_json(lock)["forecast"] == forecast


if __name__ == "__main__":
    freeze()
