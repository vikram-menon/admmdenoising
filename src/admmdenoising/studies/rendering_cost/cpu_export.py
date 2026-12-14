"""Incremental publication of independent E07-CPU seed blocks and scores."""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import unpack as unpack

from .cpu_plan import (
    ART,
    COMPONENTS,
    GUIDES,
    OUT,
    PARENTS,
    REPS,
    SCORES,
    TIMES,
    TOL,
    C,
    canonical,
    digest,
    filename,
    load_original,
    now,
    read_json,
    require,
    save_csv,
    sha256,
    write_json,
)
from .score import metrics, references
from .worker import rms

EXPORT = ART / "exports"
RECEIPTS = OUT / "receipts"
ATTEMPTS = ART / "attempts"
CHECKS = ART / "checked"
TIME_META = ("block", "parent", "repeat", "rep", "order", "key", "seeds")
ARRAY_FIELDS = ("input", "prediction", "first", "guide", "w")


def archive(path, record, images):
    """Bundle the timing record and retained pixels under one archive path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.pending")
    raw = json.dumps(record, allow_nan=False, sort_keys=True).encode()
    with tmp.open("wb") as f:
        np.savez(f, record=np.frombuffer(raw, dtype=np.uint8), **images)
    tmp.replace(path)


def check_time(r, m):
    """Require finite nonnegative components and a positive render and total time."""
    assert r["total_s"] > 0 and r["render_s"] > 0
    assert all(np.isfinite(r[k]) and r[k] >= 0 for k in TIMES)
    assert abs(sum(r[k] for k in COMPONENTS) - r["total_s"]) < 1e-8
    assert abs(r["inference_s"] + r["acquisition_s"] - r["total_s"]) < 1e-8
    assert abs(r["inference_s"] - sum(r[k] for k in COMPONENTS[2:])) < 1e-8
    assert r["calls"] == m["step"] and r["render_calls"] * r["render_batch"] == m["spp"]
    assert bool(r["guide_sha256"]) == m["guides"] and bool(r["w_sha256"]) == (m["step"] > 1)
    if m["step"]:
        assert r["denoiser_s"] > 0
    else:
        assert r["prediction_sha256"] == r["input_sha256"]
    if m["step"] > 1:
        assert r["w_min"] > 0 and abs(r["w_mean"] - m["rho"]) <= TOL["mean_w"]


def check_block(path, h, plan, block, level):
    """Validate a block's trials, arrays and matched sample identities before scoring."""
    data, arr = unpack(path)
    pid, rn = block["parent"], block["repeat"]
    assert pid in PARENTS and rn in REPS and data["block"] == block["id"]
    assert data["lock"] == h and data["level"] == level and not data.get("failed")
    methods = {k: m for k, m in plan["methods"].items() if m["tier"] <= level}
    records = data["timings"]
    assert len(records) == 3 * len(methods)
    groups = defaultdict(list)
    needed = set()
    for i, r in enumerate(records):
        rep, i2 = divmod(i, len(methods))
        key = [k for k in block["rounds"][rep] if k in methods][i2]
        assert r["parent"] == pid and r["key"] == key and r["repeat"] == rn and r["rep"] == rep + 1
        assert r["order"] == i2 and r["block"] == block["id"]
        m = methods[key]
        check_time(r, m)
        draw = plan["draws"][f"{pid}/{rn}/{m['spp']}/{m['mode']}"]
        assert draw == list(map(int, r["seeds"].split())) and r["render_calls"] == len(draw)
        assert (
            max(r["repeat_rms"], r["first_repeat_rms"], r["input_repeat_rms"]) <= TOL["repeat_rms"]
        )
        if m["mode"] == "stack" and rep:
            assert all(
                r[k + "_sha256"] == groups[key][0][k + "_sha256"] for k in ("input", "guide", "w")
            )
        groups[key].append(r)
        if rep == 0:
            for field in ARRAY_FIELDS:
                code = r[field + "_sha256"]
                if not code:
                    continue
                needed.add(code)
                a = arr[code]
                shape = {"w": (256, 256), "guide": (256, 256, 7)}.get(field, (256, 256, 3))
                assert a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all()
            if m["step"] > 1:
                w = arr[r["w_sha256"]]
                assert (
                    w.min() == r["w_min"] and abs(w.mean(dtype=float) - m["rho"]) <= TOL["mean_w"]
                )
                if m["solver"] == "scalar":
                    assert np.all(w == m["rho"])
    assert needed == set(arr) and all(digest(a) == k for k, a in arr.items())
    assert len(data["drift"]) == 2 and all(
        d["key"] == "raw@8" and d["parent"] == "glossy-held" for d in data["drift"]
    )
    traces = data["traces"]
    assert len(traces) == sum(r["calls"] for r in records)
    assert [(v["rep"], v["key"], v["step"]) for v in traces] == [
        (r["rep"], r["key"], i) for r in records for i in range(1, r["calls"] + 1)
    ]
    matched = 0
    for key, m in methods.items():
        if m["solver"] == "firefly":
            scalar = key.replace("firefly", "scalar")
            # Matching seeds alone cannot guarantee identical inputs. Check the guide pixels and
            # first prediction before attributing a difference to the penalty.
            for x, y in zip(groups[key], groups[scalar], strict=True):
                for col in ("seeds", "input_sha256", "guide_sha256", "calls", "first_sha256"):
                    assert x[col] == y[col], (pid, key, col)
            matched += 1
        if m["step"] == 8:
            for x, y in zip(groups[key], groups[key.replace("/k8/", "/k2/")], strict=True):
                if m["mode"] == "stack":
                    for col in ("input_sha256", "first_sha256", "w_sha256", "second_sha256"):
                        assert x[col] == y[col], (pid, key, col)
    return data, arr, groups, matched


def score_block(path, plan, block, data, arr, groups, sha):
    """Score retained results and first calls after timed acquisition has finished."""
    pid = block["parent"]
    old, design, run = load_original()
    entry = run["inputs"][pid]
    assert entry["split"] == "audit-v2"
    targets = references(pid)
    assert list(targets) == ["mean", "A", "B"]
    scores = []
    first = []
    for key, group in sorted(groups.items()):
        m = plan["methods"][key]
        r = group[0]
        y, z, one = (arr[r[k + "_sha256"]] for k in ("input", "prediction", "first"))
        med = {k: float(np.median([x[k] for x in group])) for k in TIMES}
        meta = dict(
            run=C["id"],
            dataset="v2",
            split=C["split"],
            family=entry["family"],
            parent=pid,
            layout=pid,
            resolution=256,
            block=block["id"],
            repeat=block["repeat"],
            seeds=r["seeds"],
            **m,
            precision="FP32",
            checkpoint=(
                design["models"]["frozen"]
                if m["model"] == "frozen"
                else "OIDN-2.3.3-CPU"
                if m["model"].startswith("oidn")
                else ""
            ),
            training_seed="",
            reference_spp=4096,
            A_sha256=entry["files"][filename(0, 1)],
            B_sha256=entry["files"][filename(0, 2)],
            prediction=path.as_posix(),
            archive_sha256=sha,
            manifest_sha256=entry["manifest_sha256"],
            **{k + "_sha256": r[k + "_sha256"] for k in ARRAY_FIELDS},
            status="verified",
        )
        for ref, t in targets.items():
            values = metrics(y, z, t)
            assert not values["zero_denominator"]
            scores.append(dict(**meta, reference=ref, **values, **med))
            if m["step"] > 1:
                first.append(
                    dict(
                        source=key,
                        parent=pid,
                        spp=m["spp"],
                        repeat=r["repeat"],
                        input_sha256=r["input_sha256"],
                        prediction_sha256=r["first_sha256"],
                        reference=ref,
                        **metrics(y, one, t),
                    )
                )
    return dict(quality=scores, first=first)


def accept(path, h, plan, block, level):
    """Publish an acceptance receipt only after validation and scoring succeed."""
    tick = time.perf_counter()
    data, images, groups, pairs = check_block(path, h, plan, block, level)
    file = sha256(path)
    scores = score_block(path, plan, block, data, images, groups, file)
    out = CHECKS / (block["id"] + ".json")
    write_json(out, scores)
    receipt = dict(
        id=block["id"],
        level=level,
        lock=h,
        utc=now(),
        path=path.as_posix(),
        sha256=file,
        bytes=path.stat().st_size,
        arrays=len(images),
        timings=len(data["timings"]),
        predictions=len(groups),
        pairs=pairs,
        traces=len(data["traces"]),
        quality=len(scores["quality"]),
        controls=len(scores["first"]),
        score_file=out.as_posix(),
        score_sha256=sha256(out),
        check_score_s=time.perf_counter() - tick,
        load=data["load"],
        started=data["begin"],
        ended=data["end"],
        peak_bytes=data["peak"]["peak_bytes"],
    )
    target = RECEIPTS / (block["id"] + ".json")
    assert not target.exists()
    write_json(target, receipt)
    return receipt


def receipt(block, h):
    """Validate the stored block receipt against the current plan digest."""
    record = read_json(RECEIPTS / (block["id"] + ".json"))
    assert record["id"] == block["id"] and record["lock"] == h
    require(Path(record["path"]), record["sha256"])
    require(Path(record["score_file"]), record["score_sha256"])
    return record


def collect(h, plan):
    """Gather accepted CPU exports and mark missing blocks separately."""
    combined = {
        k: [] for k in ("timings", "traces", "drift", "quality", "first", "resources", "warmups")
    }
    for block in plan["blocks"]:
        if not (RECEIPTS / (block["id"] + ".json")).exists():
            continue
        r = receipt(block, h)
        d = read_json(Path(r["score_file"]))
        with np.load(r["path"], allow_pickle=False) as f:
            data = json.loads(f["record"].tobytes())
        for k in ("quality", "first"):
            combined[k].extend(d[k])
        for k in ("timings", "traces", "drift", "warmups"):
            combined[k].extend(data[k])
        resource = {k: v for k, v in r.items() if k != "load"}
        combined["resources"].append(
            dict(
                **resource,
                scene_init_s=data["scene_init_s"],
                export_s=data["checkpoint_s"],
                **r["load"],
            )
        )
    return combined
