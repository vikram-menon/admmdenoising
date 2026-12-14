"""Reference-free T4 quality and interleaved timing worker for E10 only."""

import gc
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.studies.denoiser_transfer.optix import Optix
from admmdenoising.studies.pooled_variance.scenes import build
from admmdenoising.studies.rendering_cost import worker as w


def scene(rec, guided):
    """Build the requested guided or color-only scene after checking asset digests."""
    for part in rec.get("parts", []):
        assert sha256(Path(part["file"])) == part["hash"]
    spec = build(w.mi, rec, ".")
    if not guided:
        spec["integrator"] = spec["integrator"]["beauty"]
    s = w.mi.load_dict(spec)
    assert list(s.sensors()[0].film().size()) == [256, 256]
    if guided:
        assert list(s.integrator().aov_names()) == [
            "beauty.R",
            "beauty.G",
            "beauty.B",
            "beauty.A",
            "albedo.R",
            "albedo.G",
            "albedo.B",
            "normal.X",
            "normal.Y",
            "normal.Z",
            "depth.T",
        ]
    return s


def quality(start, doc, hw, plan):
    """Run quality inference on staged observations without access to targets."""
    records = []
    images = {}
    for item in doc["items"][start : start + 20]:
        assert time.time() < plan["cutoff"]
        i = item["index"]
        w.progress(quality=i)
        p = Path(item["file"])
        assert sha256(p) == item["sha256"]
        with np.load(p, allow_pickle=False) as z:
            x = dict(z)
        assert set(x) == {"normal", "albedo", "beauty", "camera"}
        assert all(w.digest(x[k]) == item["inputs"][k] for k in ("albedo", "beauty", "normal"))
        assert x["camera"].tolist() == item["camera"]
        x["camera"] = item["camera"]
        w.sync()
        tick = time.perf_counter()
        denoise = Optix(x)
        first = time.perf_counter()
        pred = denoise(x["beauty"])
        w.sync()
        end = time.perf_counter()
        assert pred.shape == (256, 256, 3) and pred.dtype == np.float32 and np.isfinite(pred).all()
        rerun = 0.0
        if i == 0 and doc["split"] == "audit-v2":
            rerun = w.rms(pred.astype(float) - Optix(x)(x["beauty"]))
            assert rerun <= w.TOL["repeat_rms"]
        images[str(i)] = pred
        records.append(
            dict(
                case=item["case"],
                sha256=item["sha256"],
                prediction_sha256=w.digest(pred),
                repeat_rms=rerun,
                setup_s=first - tick,
                denoiser_s=end - first,
                total_s=end - tick,
            )
        )
        del denoise
    assert len(records) == 20
    w.save(
        f"quality-{start:03d}",
        dict(records=records, plan=doc["plan"], lock=doc["lock"], hardware=hw),
        images,
    )


def benchmark(block, doc, hw, plan):
    """Execute the interleaved timing schedule for a single parent scene."""
    pid = block["parent"]
    name = block["id"]
    methods = plan["methods"]
    rec = plan["recipes"][pid]
    assert rec["split"] == doc["split"] and pid in plan["config"]["parents"]
    w.progress(loading=name)
    tick = time.perf_counter()
    scenes = {g: scene(rec, g) for g in (False, True)}
    w.sync()
    cold = time.perf_counter() - tick

    def call(k, r):
        """Measure one scheduled configuration within the worker deadline."""
        assert time.time() < plan["cutoff"]
        m = methods[k]
        ids = plan["seeds"][pid][str(m["spp"]) + "-" + str(r)][m["mode"]]
        return w.measure(scenes[m["guides"]], rec["camera"][:2], m, ids)

    warm = []
    for k in plan["rule"]["jobs"]:
        w.progress(block=name, warming=k)
        for r in (1, 2, 3):
            info, _, _ = call(k, r)
            warm.append(dict(key=k, render_repeat=r, seconds=info["total_s"], calls=info["calls"]))
    pre = w.monitor()
    start = w.utc()
    seen, images, records = {}, {}, []
    for order, (key, r, rep) in enumerate(block["jobs"]):
        if order % 6 == 0:
            w.progress(block=name, measuring=order, key=key)
        info, values, traces = call(key, r)
        row = dict(key=key, render_repeat=r, rep=rep, order=order, trace=traces, **info)
        # Retain pixels from the first timing repetition for each independent render. Later
        # repetitions check stability against those pixels.
        if rep == 1:
            assert (key, r) not in seen
            seen[key, r] = row
            for a in values.values():
                images.setdefault(w.digest(a), a.copy())
        previous = seen[key, r]
        for field in ("input_sha256", "guide_sha256", "c_sha256", "w_sha256"):
            assert info[field] == previous[field]
        for label, field in (("first", "first_sha256"), ("z", "prediction_sha256")):
            err = w.rms(values[label].astype(float) - images[previous[field]])
            assert err <= w.TOL["repeat_rms"], (pid, key, rep, err)
            row[label + "_repeat_rms"] = err
        records.append(row)
    post = w.monitor()
    for r in (1, 2, 3):
        s = seen["matched/frozen/k8/scalar@8", r]
        f = seen["matched/frozen/k8/firefly@8", r]
        assert (s["input_sha256"], s["c_sha256"]) == (f["input_sha256"], f["c_sha256"])
        assert (
            w.rms(images[s["first_sha256"]].astype(float) - images[f["first_sha256"]])
            <= w.TOL["first_rms"]
        )
    assert len(records) == 54 and len(warm) == len(seen) == 18
    w.save(
        name,
        dict(
            name=name,
            parent=pid,
            plan=doc["plan"],
            lock=doc["lock"],
            design=doc["design"],
            hardware=hw,
            scene_cold_s=cold,
            pre=pre,
            post=post,
            started=start,
            records=records,
            warmups=warm,
            duration_s=time.perf_counter() - tick,
        ),
        images,
    )


def main():
    """Validate the supplied design and lock before starting remote work."""
    assert __debug__
    doc = read_json(Path("upload-index.json"))
    plan = read_json(Path("design.json"))
    assert sha256(Path("design.json")) == doc["design"]
    assert sha256(Path(w.__file__)) == plan["worker"] and plan["split"] == doc["split"]
    assert len(doc["items"]) == 120 and len(plan["methods"]) == 6
    if doc["split"] == "test-v2":
        assert doc["lock"] and doc["lock"] == sha256(Path("analysis-plan.json"))
        lock = read_json(Path("analysis-plan.json"))
        assert lock["all_gates_passed"] and all(lock["gates"].values())
        assert lock["timing_design"] == doc["design"]
        assert [v["case"] for v in lock["test_cases"]] == [v["case"] for v in doc["items"]]
    else:
        assert doc["split"] == "audit-v2" and doc["lock"] is None
    assert sha256(Path("frozen.pth")) == plan["models"]["frozen"]
    hw = w.setup({"none", "oidn", "optix", "frozen"})
    assert (
        "T4" in hw["gpu"]
        and hw["oidn"] == plan["models"]["oidn"]
        and hw["optix"] == plan["models"]["optix"]
    )
    write_json(Path("hardware.json"), hw)
    mode = sys.argv[1]
    assert mode in ("pilot", "quality", "replay")
    if mode == "pilot":
        assert doc["split"] == "audit-v2"
    if mode in ("pilot", "quality"):
        for i in range(0, 20, 20) if mode == "pilot" else range(0, 120, 20):
            p = Path(f"quality-{i:03d}.receipt.json")
            if p.exists():
                rec = read_json(p)
                assert sha256(Path(rec["file"])) == rec["sha256"]
            else:
                quality(i, doc, hw, plan)
    if mode in ("pilot", "replay"):
        for b in plan["blocks"]:
            p = Path(b["id"] + ".receipt.json")
            if p.exists():
                rec = read_json(p)
                assert sha256(Path(rec["file"])) == rec["sha256"]
            else:
                benchmark(b, doc, hw, plan)
            gc.collect()
            w.torch.cuda.empty_cache()
    w.progress(done=True, mode=mode)


if __name__ == "__main__":
    main()
