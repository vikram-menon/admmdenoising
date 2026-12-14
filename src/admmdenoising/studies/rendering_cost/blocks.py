"""Run one priority group at a time, verifying every independent parent export."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import unpack as unpack
from admmdenoising.paths import source_file

from .plan import (
    ART,
    OUT,
    ROOT,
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
from .queue import launch, retrieve, status

LOCK = OUT / "execution-plan.json"
SPEC = OUT / "design.json"
RECEIPTS = OUT / "receipts"


def check_plan():
    """Require the active session to match the locked timing plan."""
    key = require(LOCK, read_json(OUT / "execution-plan-sha256.json")["sha256"])
    plan = read_json(LOCK)
    require(SPEC, plan["design_sha256"])
    require(OUT / "run.json", plan["run_sha256"])
    require(source_file("e07_worker.py"), plan["worker_sha256"])
    assert read_json(OUT / "session.json")["endpoint"] == plan["session"]
    return key, plan, read_json(SPEC)


def verify(path, block):
    """Check a returned measurement block against its scene and planned trials."""
    key, plan, spec = check_plan()
    data, images = unpack(path)
    assert data["name"] == block["id"] and data["parent"] == block["parent"]
    assert data["lock"] == key and data["hardware"]["source"] == plan["worker_sha256"]
    assert data["hardware"]["gpu"] == plan["hardware"]["gpu"]
    assert data["pre"]["free_bytes"] > 2**30 and data["post"]["free_bytes"] > 2**30
    assert plan["utc"] < data["begin"] <= data["started"] < data["post"]["utc"]
    assert len(images) > 0
    for h, x in images.items():
        assert (
            digest(x) == h
            and x.shape == (256, 256, 3)
            and np.isfinite(x).all()
            and x.dtype == np.float32
        )
    assert len(data["records"]) == len(block["jobs"])
    warm = {(w["key"], w["render_repeat"]) for w in data["warmups"]}
    assert len(warm) == len(data["warmups"]) == len(block["jobs"]) // 3
    assert warm == {(k, r) for k, r, _ in block["jobs"]}
    assert all(
        w["seconds"] > 0 and w["calls"] == spec["methods"][w["key"]]["step"]
        for w in data["warmups"]
    )
    cases = {}
    refs = set()
    tol = C["tolerances"]
    for i, (job, row) in enumerate(zip(block["jobs"], data["records"], strict=True)):
        k, r, rep = job
        m = spec["methods"][k]
        assert [row["key"], row["render_repeat"], row["rep"]] == job and row["order"] == i
        assert row["calls"] == len(row["trace"]) == m["step"]
        assert row["total_s"] > 0 and row["render_s"] > 0 and np.isfinite(row["total_s"])
        assert row["render_calls"] * row["render_batch"] == m["spp"]
        assert row["render_calls"] == len(
            plan["seeds"][block["parent"]][f"{m['spp']}-{r}"][m["mode"]]
        )
        aov = m["guides"] or m["model"] in plan["use_aov_for_model"]
        assert (row["guide_sha256"] is not None) == aov
        assert (row["c_sha256"] is not None) == (m["model"] == "1k-spatial")
        if m["rho"] is not None:
            assert abs(row["w_mean"] - m["rho"]) <= tol["weight_mean_abs"]
        for step, t in enumerate(row["trace"], 1):
            assert step == t["step"] and t["denoiser_s"] > 0
            assert all(np.isfinite(v) for v in t.values() if v is not None)
        assert max(row["first_repeat_rms"], row["z_repeat_rms"]) <= tol["repeat_rms"]
        if rep == 1:
            assert (k, r) not in cases
            cases[k, r] = row
            refs.update(
                row[field] for field in ("prediction_sha256", "first_sha256", "input_sha256")
            )
        else:
            for col in ("input_sha256", "w_sha256", "c_sha256", "guide_sha256"):
                assert row[col] == cases[k, r][col]
    assert refs == set(images)
    paired = 0
    for (k, r), row in cases.items():
        m = spec["methods"][k]
        if m["solver"] in ("firefly", "pooled"):
            base = cases[f"matched/{m['model']}/k8/scalar@{m['spp']}", r]
            for col in ("input_sha256", "guide_sha256", "c_sha256"):
                assert row[col] == base[col]
            err = np.sqrt(
                np.mean(
                    (images[row["first_sha256"]].astype(float) - images[base["first_sha256"]]) ** 2
                )
            )
            assert err <= tol["first_rms"]
            paired += 1
    return dict(
        outputs=len(cases),
        timed=len(data["records"]),
        arrays=len(images),
        pairs=paired,
        duration=data["duration"],
        traces=sum(len(v["trace"]) for v in cases.values()),
        peak_kib=data["post"]["rss_peak_kib"],
        gpu=data["post"]["gpu"],
        remote_free=data["post"]["free_bytes"],
    )


def record(t, block, item):
    """Bind an accepted block to its local export and completion receipt."""
    id = block["id"]
    tick = time.monotonic()
    assert item["file"] == id + ".npz"
    file = retrieve(t, item)
    checked = verify(file, block)
    entry = dict(
        **checked,
        remote=item,
        verified=now(),
        check=checkpoint(),
        controller=sha256(Path(__file__)),
        export_s=time.monotonic() - tick,
    )
    immutable(RECEIPTS / (id + ".json"), entry)
    print(
        now(),
        "VERIFIED",
        id,
        checked["timed"],
        "rows",
        round(checked["duration"], 1),
        "s, export",
        round(entry["export_s"], 1),
        "s",
        flush=True,
    )


def forecast(plan, spec):
    """Estimate remaining measurement work from completed blocks."""
    rates = {}
    done = {}
    for p in RECEIPTS.glob("*.json"):
        d = read_json(p)
        done[p.stem] = d["duration"]
        b = spec["blocks"][int(p.stem[:2])]
        if not b["parent"] == "media-haze":
            rates.setdefault(b["stage"], []).append(d["duration"])
    estimates = plan["forecast"]["block_seconds"]
    remaining = {
        b["id"]: float(np.median(rates[b["stage"]]))
        if b["stage"] in rates and b["parent"] != "media-haze"
        else estimates[b["id"]]
        for b in spec["blocks"]
        if b["id"] not in done
    }
    state = checkpoint()
    state.update(
        done=len(done),
        remaining_s=sum(remaining.values()) + len(remaining) * 12,
        predicted_next_s=next(iter(remaining.values()), 0),
        observed_duration_s=sum(done.values()),
    )
    write_json(OUT / "forecasts" / f"{len(done):02d}.json", state)
    return state


def operate(t, action):
    """Dispatch the next eligible priority group and verify returned exports."""
    key, plan, spec = check_plan()
    all_blocks = spec["blocks"]
    wanted = action.removeprefix("run-")
    if action == "run":
        wanted = "all"
    assert wanted in ("all", *C["stages"])
    for block in all_blocks:
        receipt = RECEIPTS / (block["id"] + ".json")
        if receipt.exists():
            x = read_json(receipt)
            require(ART / "exports" / x["remote"]["file"], x["remote"]["sha256"])
    for stage in C["stages"]:
        todo = [
            b
            for b in all_blocks
            # A receipt marks the complete block as accepted. Partial
            # exports must not advance the queue.
            if b["stage"] == stage and not (RECEIPTS / (b["id"] + ".json")).exists()
        ]
        if not todo:
            continue
        if wanted not in ("all", stage):
            break
        # Isolate each BM3D process because its native library holds allocations.
        size = 1 if stage == "bm3d" else 10
        for first in range(0, len(todo), size):
            group = todo[first : first + size]
            f = forecast(plan, spec)
            print(stage, f, flush=True)
            if f["work_seconds"] <= f["predicted_next_s"] + 30 or f["free_gib"] < 3:
                raise TimeoutError("Reserve export and closeout time")
            stat = status(t)
            if stat["exit"] is not None and not all(b["id"] in stat["receipts"] for b in group):
                launch(t, "batch", dict(sha256=key, blocks=[b["id"] for b in group]))
            pending = {b["id"]: b for b in group}
            count = 0
            while pending:
                time.sleep(6 if count == 0 else 18)
                try:
                    stat = status(t)
                except Exception as exc:
                    print("Recheck connection", t.safe(exc), flush=True)
                    time.sleep(8)
                    stat = status(t)
                count += 1
                for id in list(pending):
                    if id in stat["receipts"]:
                        record(t, pending[id], stat["receipts"][id])
                        pending.pop(id)
                        forecast(plan, spec)
                if stat["exit"] is not None and pending:
                    print(stat["log"], flush=True)
                    raise RuntimeError(f"Worker exit {stat['exit']} {stat['record']}")
                if count % 5 == 1 or not pending:
                    print(now(), stat["record"], "pending", len(pending), flush=True)
                if checkpoint()["work_seconds"] <= 0:
                    raise TimeoutError("E07 closeout time")
            for _ in range(8):
                if stat["exit"] is not None:
                    break
                time.sleep(3)
                stat = status(t)
            assert stat["exit"] == 0, stat["log"]
