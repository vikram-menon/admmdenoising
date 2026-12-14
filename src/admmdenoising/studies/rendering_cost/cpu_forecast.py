"""CPU-only workload model. It has no access to prediction quality."""

from statistics import median

from admmdenoising.paths import source_file

from .cpu_plan import (
    ART,
    DESIGN,
    OUT,
    PARENTS,
    PLAN,
    RUN,
    C,
    canonical,
    clock_state,
    immutable,
    keys_for,
    now,
    read_json,
    require,
    sha256,
    verify_design,
    write_json,
)


def code_hashes():
    """Record the CPU measurement sources that the forecast assumes."""
    return {
        p.as_posix(): sha256(p)
        for p in [
            source_file(f"e07cpu_{s}.py")
            for s in ("engine", "plan", "pilot", "run", "forecast", "export")
        ]
    }


def model_costs(spec, pilot):
    """Use each parent's warmed raw and guide render costs, calibrated by measured workloads."""
    heavy = C["pilot_cost"]
    rows = pilot["parents"]
    measures = spec["methods"]

    def mid(key, field):
        """Take the median measured component across the heavy pilot scenes."""
        return median(rows[p]["timed"][key][field] for p in heavy)

    def prop(p, key):
        """Look up one parent's observed acquisition time."""
        return rows[p]["timed"][key]["acquisition_s"]

    # Relative scaling is derived from warmed scene-specific, not T4, samples.
    ratios = {
        k: median(prop(p, k) / prop(p, "raw@32") for p in heavy)
        for k in ("raw@128", "oidn/single@32", "frozen/k2/scalar@32")
    }
    costs = {}
    for pid in PARENTS:
        observed = rows[pid]["timed"]
        costs[pid] = {}
        for key, m in measures.items():
            s = m["spp"]
            k = m["step"]
            model = m["model"]
            if m["mode"] == "stack":
                acq = prop(pid, "frozen/k2/scalar@8") * (s / 8)
                if s == 32:
                    acq = 0.5 * (acq + prop(pid, "raw@32") * ratios["frozen/k2/scalar@32"])
                if m["guides"]:
                    acq *= max(1.0, prop(pid, "oidn/single@8") / prop(pid, "raw@8"))
            else:
                if s == 8:
                    acq = prop(pid, "raw@8")
                elif s == 16:
                    acq = (2 * prop(pid, "raw@8") + prop(pid, "raw@32") / 2) / 2
                elif s == 32:
                    acq = prop(pid, "raw@32")
                else:
                    acq = prop(pid, "raw@32") * ratios["raw@128"] * s / 128
                if m["guides"]:
                    acq = prop(pid, "oidn/single@8") if s == 8 else acq * ratios["oidn/single@32"]
            if k:
                src = {"frozen": "frozen", "oidn": "oidn", "oidn-rgb": "rgb"}[model] + "/single@8"
                inference = mid(src, "inference_s") + (k - 1) * (mid(src, "denoiser_s") + 0.004)
                if m["mode"] == "stack":
                    inference += 0.001 * s + (0.004 if m["solver"] == "firefly" else 0)
            else:
                inference = 0.001
            if key in observed:
                seconds = observed[key]["total_s"]
            else:
                seconds = acq + inference
            # Untimed stability reductions, checksums and row handling.
            costs[pid][key] = seconds + 0.006 * k + 0.008
    return costs


def project(spec, costs, level, remaining, common, seen=None):
    """Project the remaining time for a workload tier given completed blocks."""
    keys = keys_for(spec["methods"], level)
    rows = {}
    scene_first = set()
    for block in remaining:
        pid = block["parent"]
        dur = 0.0
        if pid not in scene_first and pid not in (seen or set()):
            dur = sum(costs[pid][k] for k in keys) + 4
            scene_first.add(pid)
        # Three fresh repetitions, reference checks, output, load check, two anchors.
        rows[block["id"]] = dur + 3 * sum(costs[pid][k] for k in keys) + 2 * common + 6
    points = sum(spec["methods"][k]["role"] != "control" for k in keys)
    return dict(
        level=level,
        keys=len(keys),
        settings=points,
        controls=len(keys) - points,
        block_s=rows,
        predicted_s=sum(rows.values()),
        estimated_gib=(len(keys) * len(remaining) * 3 * 0.0008) + 1.2,
    )


def choose(spec, costs, common, remaining, current=6, progress=(), seen=None, state=None):
    """Choose the feasible tier using runtime headroom and prior progress."""
    state = state or clock_state()
    # The final 20 minutes are always protected, plus a separate verification/analysis allowance.
    time_available = state["stop_measurements_remaining_s"]
    target = state["target_remaining_s"]
    buffer = 600 if len(remaining) > 5 else 380
    ratios = [r["wall_s"] / r["projected_s"] for r in progress if r["projected_s"] > 0]
    # Slow recent measurements can raise the forecast. Faster
    # ones never reduce it below the pilot estimate.
    scale = max(1.0, median(ratios[-6:])) if ratios else 1.0
    candidates = []
    for i in range(1, current + 1):
        f = project(spec, costs, i, remaining, common, seen)
        forecast = f["predicted_s"] * scale
        margin = 1.15 if len(ratios) < 3 else 1.10
        # Target completion first. Only the core may spend contingency to preserve coverage.
        hard_ok = forecast * margin + buffer <= time_available
        target_ok = forecast * margin + buffer + 1200 <= target
        fits = hard_ok and (i <= 3 or target_ok) and f["estimated_gib"] + 3.0 < state["free_gib"]
        candidates.append(
            dict(
                **f,
                within_target=target_ok,
                within_limit=hard_ok,
                eligible=fits,
                protected_forecast_s=forecast * margin,
                margin=margin,
            )
        )
    level = max((x["level"] for x in candidates if x["eligible"]), default=0)
    return dict(
        state=state,
        level=level,
        scale=scale,
        additional_analysis_s=buffer,
        protected_closeout_s=1200,
        candidates=candidates,
        blocks_left=len(remaining),
    )


def selected(forecast):
    """Return the chosen workload estimate if any tier fits."""
    return forecast["candidates"][forecast["level"] - 1] if forecast["level"] else None


def freeze():
    """Bind the compatible pilot and forecast to a new execution plan."""
    assert not PLAN.exists()
    spec = verify_design()
    pilot = read_json(OUT / "pilot.json")
    assert pilot["compatible"] and pilot["design"] == sha256(DESIGN)
    assert all(sha256(source_file(f"e07cpu_{k}.py")) == h for k, h in pilot["sources"].items())
    costs = model_costs(spec, pilot)
    common = pilot["historical"]["glossy-held"]["acquisition"]["8"]["native_s"]
    forecast = choose(spec, costs, common, spec["blocks"])
    level = forecast["level"]
    keys = keys_for(spec["methods"], level)
    # Keep tier 1 candidates frozen even when only partial coverage is projected.
    initial = keys or keys_for(spec["methods"], 1)
    plan = dict(
        id=C["id"],
        utc=now(),
        config=C,
        rules=spec["rules"],
        design_sha256=sha256(DESIGN),
        run_sha256=sha256(RUN),
        pilot_sha256=sha256(OUT / "pilot.json"),
        source=code_hashes(),
        hardware_sha256=sha256(OUT / "hardware.json"),
        initial_level=level,
        methods={k: spec["methods"][k] for k in initial},
        draws=spec["draws"],
        blocks=[
            dict(b, rounds=[[k for k in row if k in initial] for row in b["rounds"]])
            for b in spec["blocks"]
        ],
        costs=costs,
        common_s=common,
        forecast=forecast,
        warmups="One discarded independent run per retained setting after scene creation or restart.",
        drift="Same glossy-held raw 8-spp draw before and after each seed block. Report ratios, no timing correction.",
        guard="Clear prechecks require no E09, <12.5% system load and busiest other process <0.85 core. Quarantine a full timing window on E09 or outside load above two cores for a period >2s, repeat in the same order after clearance. Check at ~8s and round ends, between trials. Discard a whole block if mean external load >1.65 cores, or interference during warmup/drift.",
        order="Cost-pilot parents first, PCG64 randomized parent, seed and method order within three rounds. Filter order only for coverage.",
        adaptive="Compute-only forecasts after each block. Drop whole highest remaining pair/tier for time or resources. Archive partial rows. No selection by outcome.",
        expected=dict(
            timed=len(initial) * 90, predictions=len(initial) * 30, scores=len(initial) * 90
        ),
    )
    h = immutable(PLAN, plan)
    immutable(OUT / "execution-plan-sha256.json", dict(sha256=h))
    print(
        "Locked",
        h,
        "level",
        level,
        "total settings",
        len(initial),
        "forecasts in seconds",
        [round(f["predicted_s"]) for f in forecast["candidates"]],
        flush=True,
    )


def locked():
    """Check the execution digest, run identity and configuration before reuse."""
    h = require(PLAN, read_json(OUT / "execution-plan-sha256.json")["sha256"])
    plan = read_json(PLAN)
    assert plan["config"] == C and plan["id"] == C["id"]
    for path, k in (
        (DESIGN, "design_sha256"),
        (RUN, "run_sha256"),
        (OUT / "pilot.json", "pilot_sha256"),
        (OUT / "hardware.json", "hardware_sha256"),
    ):
        require(path, plan[k])
    assert plan["source"] == code_hashes()
    return h, plan


if __name__ == "__main__":
    freeze()
