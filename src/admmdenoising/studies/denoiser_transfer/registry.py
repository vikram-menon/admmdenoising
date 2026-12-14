"""Pre-sweep inventory and deterministic E06 selection, no audit results."""

import shutil
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from admmdenoising.paths import source_file

from .plan import (
    ART,
    CFG,
    DEV,
    ID,
    LOCAL,
    OIDNS,
    PREV,
    REPORT,
    cases,
    check_run,
    grid,
    immutable,
    methods,
    pilot,
    read_json,
    require,
    save_csv,
    sha256,
    single,
)


def capabilities(optix="pending"):
    """Describe each adapter's guide requirements and available hardware support."""
    plan = check_run()
    rows = []
    for m in CFG["roster"] + ["raw", "gmon", "cap5x2", "oidn/cap", "oidn/gmon", "1k-spatial/cap"]:
        a = m.split("/")[0]
        d = plan["backend"]["assets"].get(a, {})
        sample = m == "sbmc" or a == "1k-spatial" or "gmon" in m
        loop = m in LOCAL or (m == "optix" and optix == "supported")
        reason = ""
        engine = "CPU"
        settings = "no D"
        guides = "none"
        if a in OIDNS:
            settings = "OIDN 2.3.3 CPU RT HDR, cleanAux false, auto exposure, default quality"
            if a == "oidn":
                guides = "albedo+signed world normal"
        elif a in ("1k-spatial", "1k-uniform", "frozen", "drunet"):
            settings = "KAIR color DRUNet" if a == "drunet" else "KAIR FFDNet " + a
            engine = "DirectML FP32 AMD Radeon RX 6800S"
        elif m == "bm3d":
            settings = "Tampere bm3d 3.0.9 LC opp HT+Wiener, nonprofit noncommercial"
        elif m == "optix":
            engine = "NVIDIA Colab T4"
            settings = "OptiX HDR stateless"
            guides = "albedo+sensor normal if supported"
            reason = (
                ""
                if loop
                else (
                    "AMD-only local DXGI. One conditional T4 pilot authorized"
                    if optix == "pending"
                    else optix
                )
            )
        elif m == "sbmc":
            engine = "unsupported"
            settings = "Adobe SBMC gharbi2019_sbmc standalone"
            guides = "per-path features"
            reason = "v2 lacks per-sample diffuse/specular, first/diffuse hit guides and vertex probabilities, directions and types. Patched PBRTv2 paths cannot reproduce Mitsuba draws. No arbitrary RGB iterate."
        rows.append(
            dict(
                model=m,
                eligible=loop,
                representative=m in CFG["representatives"].values(),
                standalone="unsupported" if m == "sbmc" else optix if m == "optix" else "supported",
                engine=engine,
                settings=settings,
                individual_samples_direct=sample,
                d_guides=guides,
                solver_guides="pooled and donor shuffles only" if loop else "n/a",
                sample_W="all except scalar" if loop else "n/a",
                sigma_255="/".join(map(str, CFG["sigma_255"].get(a, []))),
                conditioning="positive firefly alpha=0.9"
                if a == "1k-spatial"
                else "uniform"
                if a in ("frozen", "drunet", "bm3d", "1k-uniform")
                else "none",
                units="bounded asinh sigma/255"
                if a in ("frozen", "1k-spatial", "1k-uniform", "drunet", "bm3d")
                else "linear",
                checkpoint=CFG["drunet_sha256"] if m == "drunet" else d.get("sha256", ""),
                training="1k updates"
                if a.startswith("1k")
                else "pretrained"
                if a in (*OIDNS, "drunet", "frozen", "sbmc", "optix")
                else "classical/identity",
                reason=reason,
            )
        )
    return rows


def inventory():
    """Check pilot coverage and estimate the work needed for the full sweep."""
    report = {}
    designs = {}
    estimate = {}
    for m in LOCAL:
        name = REPORT / "pilot" / (m + ".json")
        if not name.exists():
            print("Awaiting pilot", m)
            continue
        entry = read_json(name)
        path = name.with_name(m + "-plan.json")
        require(path, entry["plan"])
        plan = read_json(path)
        assert plan["methods"] == pilot(m) and len(entry["rows"]) == 4 and entry["closed"]
        assert all(len(r["outputs"]) == len(plan["methods"]) for r in entry["rows"])
        for k, h in plan["code"].items():
            require(source_file(k), h)
        times = [r["median_call_s"] for r in entry["rows"]]
        report[m] = dict(sha256=sha256(name), pilot=entry)
        # Upper bounds assume distinct matched K centers and no archive reuse.
        cost = 60 * (len(CFG["sigma_255"][m]) + 36 * 7 + 7 * 11) + 120 * (1 + 12 * 11)
        if m in OIDNS:
            cost += 180 * 10 * 11
        if m == "oidn-rgb":
            cost += 180 * 3 * 11
        estimate[m] = dict(
            calls_before_reuse=cost,
            median_D_s=float(np.median(times)),
            serial_D_s=cost * float(np.median(times)),
            peak_rss=max(r["peak_process_bytes"] for r in entry["rows"]),
            setup_s=entry["setup_s"],
        )
    for m in CFG["sigma_255"]:
        options = CFG["sigma_255"][m]
        designs[m] = dict(
            single=[single(m, s) for s in options],
            conditional_grid=[
                x for s in options for x in grid(m, s, CFG["rho"] + CFG["extension"])
            ],
            matched_template=methods(m, options[0], [2], [0.5]),
            fixed=methods(m, None, [3, 12], [0.5]) if m in OIDNS else [],
        )
    prior = read_json(PREV / "method-registry.json")
    aliases = {
        k: v
        for k, v in prior["aliases"].items()
        if k.startswith(("e02/", "historical/", "pool/")) or k.endswith(("/cap", "/cap-only"))
    }
    if len(report) != len(LOCAL):
        raise ValueError("Finish local pilot before scaling")
    immutable(REPORT / "adapter-tests.json", report)
    save_csv(REPORT / "capabilities.csv", capabilities())
    space = shutil.disk_usage(".").free
    maximum = 140 * 2**30
    assert space > maximum
    immutable(
        REPORT / "plan.json",
        dict(
            run=sha256(REPORT / "run.json"),
            cases=sha256(REPORT / "cases.json"),
            adapters=sha256(REPORT / "adapter-tests.json"),
            inventory=sha256(REPORT / "capabilities.csv"),
            designs=designs,
            previous=aliases,
            shortcuts=["raw", "gmon", "oidn/gmon", "cap5x2", "oidn/cap", "1k-spatial/cap"],
            conditional="OptiX T4 requires a successful pilot before any OptiX sweep. No SBMC paths.",
            estimates=estimate,
            budget_bytes=maximum,
            free_bytes=space,
            matched="31 each +20 fixed per OIDN, 3 extra RGB rows per differing guided center, independent and historical aliases resolved before audit.",
        ),
    )
    print(estimate, flush=True)


def rank(rows):
    """Break near-ties in normalized error by calls, elapsed time and method ID."""
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        raise ValueError("No complete configuration")
    best = min(r["q"] for r in eligible)
    # Treat scores within the configured tolerance as equivalent before comparing cost.
    tied = [r for r in eligible if r["q"] <= best + CFG["tie"]]
    return min(tied, key=lambda r: (r["step"], r["total_s"], r["method"]))


def winners(rows):
    """Pick a development winner for each solver and iteration budget."""
    return {
        str(k): {
            w: rank([r for r in rows if r["solver"] == w and r["step"] == k])
            for w in CFG["grid_weights"]
        }
        for k in CFG["grid_k"]
    }


def extend(rows):
    """Expand a grid edge only if a winning penalty lies on it."""
    picks = winners(rows)
    result = {}
    for edge, next_rho in zip((min(CFG["rho"]), max(CFG["rho"])), CFG["extension"]):
        triggers = [
            p["method"] for trio in picks.values() for p in trio.values() if p["rho"] == edge
        ]
        if triggers:
            result[str(next_rho)] = triggers
    return result


def select(rows):
    """Choose direct and iterative settings from eligible development rows."""
    d = rank([r for r in rows if r["solver"] == "single"])
    loops = [r for r in rows if r["solver"] != "single"]
    picks = winners(loops)
    return dict(
        direct=d,
        per_k=picks,
        best={w: rank([r for r in loops if r["solver"] == w]) for w in CFG["grid_weights"]},
        remaining_boundary=[
            p["method"]
            for trio in picks.values()
            for p in trio.values()
            if p["rho"] in (min(r["rho"] for r in loops), max(r["rho"] for r in loops))
        ],
    )
