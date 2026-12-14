"""Interleave independently rendered controls and loops. A seed block is the resume unit."""

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .cpu_engine import (
    Competition,
    Machine,
    cpu_tick,
    cpu_usage,
    e09_active,
    memory,
    quiet,
    quiet_gate,
)
from .cpu_export import ATTEMPTS, EXPORT, RECEIPTS, accept, archive, check_time, receipt, rms
from .cpu_forecast import choose, locked, selected
from .cpu_pilot import seeds
from .cpu_plan import (
    ART,
    DESIGN,
    OUT,
    PARENTS,
    TOL,
    C,
    clock_state,
    keys_for,
    now,
    read_json,
    sha256,
    verify_design,
    write_json,
)

FORECAST = OUT / "forecasts"


def before_trial(predicted=0):
    """Protect analysis time by checking the expected duration before starting work."""
    if clock_state()["stop_measurements_remaining_s"] < max(45, 30 + predicted * 2):
        raise TimeoutError("The next timing could consume the closeout reserve")


def log_row(path, row):
    """Append a single measurement event without rewriting earlier observations."""
    with path.open("a", encoding="utf8") as log:
        print(json.dumps(row, allow_nan=False), file=log)


def drift(engine, common, plan, block, where):
    """Time the same raw control on either side of a measurement block."""
    m = plan["methods"]["raw@8"]
    draws = plan["draws"]["common-anchor"]
    before_trial(plan["common_s"])
    start = now()
    info, _, _ = engine.measure(common, m, draws)
    return dict(
        key="raw@8",
        parent="glossy-held",
        block=block["id"],
        side=where,
        scene=block["parent"],
        repeat=block["repeat"],
        seed=draws[0],
        utc=start,
        **info,
    )


def block_run(engine, scenes, common, h, plan, block, level, warm, init, gate, attempt):
    """Warm up, interleave trials and publish a complete scene and seed block."""
    pid, rn = block["parent"], block["repeat"]
    keys = keys_for(plan["methods"], level)
    data = dict(
        block=block["id"],
        lock=h,
        level=level,
        begin=now(),
        engine_pid=os.getpid(),
        hardware=engine.properties,
        precheck=gate,
        scene_init_s=init,
        warmups=[],
        drift=[],
        timings=[],
        traces=[],
        round_load=[],
        retries=[],
        checkpoint_s=0.0,
        peak=memory(),
    )
    folder = ATTEMPTS / attempt
    folder.mkdir(parents=True, exist_ok=False)
    write_json(
        folder / "start.json",
        dict(block=block["id"], lock=h, level=level, begin=data["begin"], keys=keys),
    )
    images = {}
    first = {}
    wall = cpu_tick()
    last_screen = time.perf_counter()
    tick = cpu_tick()

    def check(force=False):
        """Screen for outside CPU work periodically and at forced block boundaries."""
        nonlocal tick, last_screen
        current = time.perf_counter()
        if current - last_screen > 8 or force:
            a = cpu_usage(tick)
            data["round_load"].append(dict(utc=now(), **a))
            # A Windows scheduler tick can dwarf very short trial intervals.
            if a["wall_s"] > 2 and a["external_cores"] > 2.0:
                raise Competition(f"Sustained external CPU usage {a}")
            if e09_active():
                raise Competition("E09 supplementary process detected")
            last_screen = time.perf_counter()
            tick = cpu_tick()
            return True
        return False

    try:
        if warm:
            for k in keys:
                check()
                before_trial(plan["costs"][pid][k])
                m = plan["methods"][k]
                seq = seeds(plan, pid, 0, m)
                info, _, _ = engine.measure(scenes[m["guides"]], m, seq)
                row = dict(
                    block=block["id"], parent=pid, key=k, seeds=" ".join(map(str, seq)), **info
                )
                data["warmups"].append(row)
                log_row(folder / "warmups.jsonl", row)
        check(True)
        data["drift"].append(drift(engine, common, plan, block, "before"))
        check(True)
        for rep, order in enumerate(block["rounds"], 1):
            sequence = [x for x in order if x in keys]
            j = begin = 0
            saved = len(data["traces"])
            while j < len(sequence):
                k = sequence[j]
                m = plan["methods"][k]
                before_trial(plan["costs"][pid][k])
                draw = seeds(plan, pid, rn, m)
                meta = dict(
                    block=block["id"],
                    parent=pid,
                    repeat=rn,
                    rep=rep,
                    order=j,
                    key=k,
                    seeds=" ".join(map(str, draw)),
                )
                utc = now()
                info, values, trace = engine.measure(scenes[m["guides"]], m, draw)
                if rep == 1:
                    for field, value in values.items():
                        images.setdefault(info[field + "_sha256"], value)
                    first[k] = info
                diffs = {}
                for field, tag in (
                    ("prediction", "repeat_rms"),
                    ("first", "first_repeat_rms"),
                    ("input", "input_repeat_rms"),
                ):
                    prev = first[k][field + "_sha256"]
                    diffs[tag] = (
                        0.0
                        if prev == info[field + "_sha256"]
                        else rms(values[field].astype(float) - images[prev])
                    )
                row = dict(**meta, utc=utc, **info, **diffs)
                data["timings"].append(row)
                data["traces"].extend(dict(**meta, **x) for x in trace)
                log_row(folder / "rows.jsonl", row)
                check_time(row, m)
                if max(diffs.values()) > TOL["repeat_rms"]:
                    raise ValueError((meta, diffs))
                j += 1
                try:
                    # A clean load check commits the current window. Keep both offsets so a later
                    # retry removes exactly the affected trials and their per-call traces.
                    if check(j == len(sequence)):
                        begin = j
                        saved = len(data["traces"])
                except Competition as exc:
                    # Discard the entire affected time window before any scoring.
                    # Preserve order and seeds. No selection by timing or outcome.
                    n = j - begin
                    bad = data["timings"][-n:]
                    record = dict(
                        reason=str(exc),
                        rep=rep,
                        start=begin,
                        stop=j,
                        load=data["round_load"].pop(),
                        utc=now(),
                    )
                    name = folder / f"quarantine-{len(data['retries']):03}.npz"
                    archive(
                        name, dict(**record, timings=bad, traces=data["traces"][saved:]), images
                    )
                    data["retries"].append(
                        dict(**record, path=name.as_posix(), sha256=sha256(name))
                    )
                    del data["timings"][-n:]
                    del data["traces"][saved:]
                    if rep == 1:
                        for key in sequence[begin:j]:
                            first.pop(key)
                        live = {
                            r[tag + "_sha256"]
                            for r in first.values()
                            for tag in ("prediction", "input", "guide", "w", "first")
                        }
                        images = {code: a for code, a in images.items() if code in live}
                    print("Holding and repeating full window", rep, begin, j, exc, flush=True)
                    gate_retry = quiet_gate("resume " + block["id"], 5)
                    data["retries"][-1]["cleared"] = gate_retry
                    tick = cpu_tick()
                    last_screen = time.perf_counter()
                    j = begin
            if rep == 1:
                t = time.perf_counter()
                archive(folder / "first-round.npz", data, images)
                data["checkpoint_s"] = time.perf_counter() - t
        data["drift"].append(drift(engine, common, plan, block, "after"))
        data.update(end=now(), peak=memory(), load=cpu_usage(wall))
        if data["load"]["external_cores"] > 1.65:
            raise Competition(f"Other workloads during block: {data['load']}")
        check(True)
        path = EXPORT / (block["id"] + ".npz")
        # A previous interrupted export cannot silently become a verified measurement.
        if path.exists():
            assert not (RECEIPTS / (block["id"] + ".json")).exists()
            path.replace(folder / "unverified-previous.npz")
        archive(path, data, images)
        record = accept(path, h, plan, block, level)
        write_json(folder / "accepted.json", record)
        return record
    except BaseException as exc:
        data.update(failed=repr(exc), utc=now(), error=traceback.format_exc(), peak=memory())
        write_json(
            folder / "error.json",
            dict(
                block=block["id"],
                error=repr(exc),
                timings=len(data["timings"]),
                utc=now(),
                traceback=data["error"],
            ),
        )
        archive(folder / "incomplete.npz", data, images)
        raise


def forecast_status(spec, plan, idx, current, progress, previous):
    """Recalculate the feasible workload from remaining blocks and actual throughput."""
    pending = plan["blocks"][idx:]
    state = clock_state()
    f = choose(spec, plan["costs"], plan["common_s"], pending, current, progress, {previous}, state)
    # Never add a tier not frozen in the plan. If tier 1 is infeasible, attempt whole blocks only.
    level = f["level"] or 1
    selected_row = selected(f) or f["candidates"][0]
    seconds = 0.0 if not pending else selected_row["block_s"][pending[0]["id"]]
    ok = (
        seconds * f["scale"] * 1.20 + 380 < state["stop_measurements_remaining_s"]
        and state["free_gib"] > 4
    )
    f.update(
        effective_level=level,
        safe_to_launch=bool(ok and pending),
        next_projected_s=seconds,
        completed=idx,
        history=progress,
    )
    write_json(FORECAST / f"{idx:02d}-{time.time_ns()}.json", f)
    write_json(
        ART / "status.json",
        dict(
            id=C["id"],
            completed=idx,
            planned=30,
            level=level,
            remaining_s=selected_row["predicted_s"] * f["scale"],
            next_s=seconds,
            **state,
        ),
    )
    return f


def run():
    """Resume at the first unaccepted block and check the machine before timing."""
    h, plan = locked()
    spec = verify_design()
    idx = 0
    current = plan["initial_level"] or 1
    progress = []
    for b in plan["blocks"]:
        if not (RECEIPTS / (b["id"] + ".json")).exists():
            break
        r = receipt(b, h)
        current = min(current, r["level"])
        state = ART / "progress" / (b["id"] + ".json")
        if state.exists():
            progress.append(read_json(state))
        idx += 1
    assert len(list(RECEIPTS.glob("*.json"))) == idx
    if idx == len(plan["blocks"]):
        print("Already verified", idx, "receipts")
        return
    quiet_gate("benchmark startup", 5)
    before_trial()
    engine = Machine()
    hw = engine.hardware()
    pilot = read_json(OUT / "hardware.json")
    for k in (
        "variant",
        "backend",
        "llvm_sha256",
        "cpu",
        "power",
        "torch_threads",
        "drjit_threads",
        "torch_device",
        "oidn_threads",
        "oidn_version",
        "torch",
        "mitsuba",
        "environment",
    ):
        assert hw[k] == pilot[k], (k, hw[k], pilot[k])
    write_json(ART / f"host-{time.time_ns()}.json", hw)
    common = engine.scene("glossy-held", False)
    engine.measure(common, plan["methods"]["raw@8"], plan["draws"]["glossy-held/heat/8/native"])
    previous = None
    scenes = None
    try:
        while idx < len(plan["blocks"]):
            block = plan["blocks"][idx]
            pid = block["parent"]
            gate = quiet_gate(block["id"])
            forecast = forecast_status(spec, plan, idx, current, progress, previous)
            if not forecast["safe_to_launch"]:
                print("Stop to protect verification and closeout", forecast["state"], flush=True)
                break
            current = forecast["effective_level"]
            print(
                "START",
                idx + 1,
                block["id"],
                "level",
                current,
                "at",
                now(),
                "seconds",
                round(forecast["next_projected_s"], 1),
                flush=True,
            )
            attempt = block["id"] + "-" + str(time.time_ns())
            tick = time.perf_counter()
            warm = pid != previous
            init = 0.0
            if warm:
                scenes = None
                scenes, init = engine.scenes(pid)
            try:
                r = block_run(
                    engine, scenes, common, h, plan, block, current, warm, init, gate, attempt
                )
            except Competition as exc:
                print(
                    "Quarantined for competition. Repeating this seed block once idle.",
                    exc,
                    flush=True,
                )
                previous = None
                time.sleep(15)
                continue
            log = dict(
                block=block["id"],
                wall_s=time.perf_counter() - tick,
                level=current,
                projected_s=forecast["next_projected_s"],
                utc=now(),
                attempt=attempt,
            )
            write_json(ART / "progress" / (block["id"] + ".json"), log)
            progress.append(log)
            idx += 1
            previous = pid
            print(
                "PASS",
                block["id"],
                r["timings"],
                "in",
                round(log["wall_s"], 2),
                "s",
                "external cores",
                round(r["load"]["external_cores"], 2),
                flush=True,
            )
        forecast_status(spec, plan, idx, current, progress, previous)
    finally:
        engine.close()
    print("Secured", idx, "seed blocks", clock_state(), flush=True)


if __name__ == "__main__":
    run()
