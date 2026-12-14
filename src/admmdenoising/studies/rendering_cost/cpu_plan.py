"""Local-only E07 supplement. Planning and integrity checks do not run any renderer."""

import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.data import canonical, filename, immutable, sources
from admmdenoising.studies.pooled_variance.metrics import save_csv

from .plan import ART as ORIGINAL_ART
from .plan import (
    ASSETS,
    E05,
    E06,
    ROOT,
    SRC,
    audit_recipe,
    digest,
    git,
    now,
    read_json,
    require,
    sha256,
    write_json,
)
from .plan import OUT as ORIGINAL

CONF = Path("configs/protocols/cpu_rendering_cost.json")
C = read_json(CONF)
OUT = Path("results/records/cpu_rendering_cost")
ART = Path("artifacts/training/followups/E07-CPU") / C["id"]
LLVM = ART / "llvm/libLLVM-20.dll"
FFD = ASSETS["frozen"]
OIDN_LIB = Path(read_json(Path("configs/protocols/pilot_checkpoints.json"))["oidn"])
FIXTURE = ORIGINAL_ART / "fixture.npz"
PLAN = OUT / "execution-plan.json"
RUN = OUT / "run.json"
DESIGN = OUT / "design.json"
ROAD = Path("report/EXPERIMENT_ROADMAP.md")
PARENTS = C["parents"]
REPS = (1, 2, 3)
TOL = C["tolerances"]
ORIG_PLAN = "d0490f8c9345e13cf4399748b707ba7bbffea3c8e74da2f5a43f60aef9cd75c9"
ORIG_LEDGER = "0b5a7a93a9b4af146eef9b0676355b9835460eec5d08dc27aa9fbf45825313a4"
LLVM_SHA = "1369ddbef3d965397138e892953d3b34053bd70a95d7c03ddbbda77f33199cf1"
COMPONENTS = (
    "render_s",
    "copy_s",
    "stats_s",
    "maps_s",
    "weight_s",
    "setup_s",
    "denoiser_s",
    "solver_sync_s",
)
TIMES = ("total_s", "inference_s", "acquisition_s", "preprocess_s", *COMPONENTS)
SCORES = (
    "rgb_rmse",
    "q",
    "dim_rmse",
    "highlight_rmse",
    "dim_bias",
    "highlight_bias",
    "raw_rgb_rmse",
)
GUIDES = ("albedo", "normal", "depth")
HIST_ROOT = ROOT.parent / "held_out"
SOURCE_NAMES = (
    "e07_worker",
    "e07_plan",
    "e07_score",
    "e07_stats",
    "e07_blocks",
    "e07_queue",
    "e06_adapters",
    "e06_plan",
    "e05_data",
    "e05_render",
    "e05_scenes",
    "weights",
    "ffdnet",
    "oidn",
    "scenes",
    "experiment_data",
    "e05_metrics",
)
ENV = dict(
    OMP_NUM_THREADS="8",
    MKL_NUM_THREADS="8",
    OMP_WAIT_POLICY="PASSIVE",
    KMP_BLOCKTIME="0",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="-1",
    HIP_VISIBLE_DEVICES="-1",
    ROCR_VISIBLE_DEVICES="-1",
)
RENDER_RULES = {
    "scope": "Fresh audit-v2 CPU draws only. Reference images only in scoring.",
    "draws": "Two drawing paths, native spp and independent single rays. Interchangeable optional AOVs within a path reuse the same draw list. Verify input equality before claiming a matched comparison. Warmups, acquisition and historical checks have separate seeds.",
    "input": "Float64 arithmetic mean of individual draws rounded to FP32. Native draw buffers are FP32. No reuse of acquisitions between timed calls.",
    "clock": "perf_counter_ns, ready scene to contiguous CPU linear RGB, with Dr.Jit barriers. No reference, diagnostics, image hashing, I/O, model or scene loading inside.",
    "inference": "End to end less render and copy intervals. Includes per-sample aggregation and statistics even though they are streamed, guide unpacking, map, W, setup, actual calls, updates and final synchronization.",
    "statistics": "Seed-mean error and median of three per-seed medians for time. Equal parent means, or parent medians as labeled. Float64 mean image primary, then A and B. PCG64 paired parent draws with replacement, 10000 draws seed 74007. Linear RGB RMSE across spp. q only for same spp. Dim/highlight use luminance p25/p99.",
    "budget": "Best measured time-feasible RGB RMSE. Joint hits require strictly improving error beyond 1e-7 and no overrun. No self matches in equivalent-target queries.",
    "penalty": "W only within scalar/firefly, identical first call for iteration. Batched scalar and native direct times measured independently. No adjustment using reference or scores.",
    "compatibility": "Two 256-square historical layouts, independent fresh CPU vs archived input ensemble at each spp. Error ratio to median archived RMSE against mean of both historical reference images. Compare relative RGB means and 16x16 tile means to reference. Compare AOVs to matched-spp archive average. See tolerances fixed before pilot.",
    "priority": "Largest complete tier before scoring. Consider optional pairs cumulatively in order, only if protected. Include a native scalar control per scalar. Trim extensions then highest tiers by timing/availability only. Never truncate a solve or discard a parent because of its score.",
}


def clock_state():
    """Report the remaining acquisition and closeout time from the shared clock."""
    stamp = datetime.now(timezone.utc)
    fields = {
        k: (datetime.fromisoformat(C[k + "_utc"]) - stamp).total_seconds()
        for k in ("target", "stop_measurements", "deadline")
    }
    return dict(
        utc=stamp.isoformat(),
        elapsed_s=(stamp - datetime.fromisoformat(C["start_utc"])).total_seconds(),
        free_gib=shutil.disk_usage(".").free / 2**30,
        available_gib=psutil.virtual_memory().available / 2**30,
        **{k + "_remaining_s": v for k, v in fields.items()},
    )


def load_original():
    """Read the original design and execution records for the CPU comparison."""
    require(ORIGINAL / "closeout.json", ORIG_LEDGER)
    require(ORIGINAL / "execution-plan.json", ORIG_PLAN)
    old = read_json(ORIGINAL / "execution-plan.json")
    assert old["id"] == "e07-20261212-t4" and old["config"]["parents"] == PARENTS
    require(ORIGINAL / "design.json", old["design_sha256"])
    require(ORIGINAL / "run.json", old["run_sha256"])
    return old, read_json(ORIGINAL / "design.json"), read_json(ORIGINAL / "run.json")


def registry():
    """Translate historical method settings into the permitted CPU workload tiers."""
    require(E06 / "lock.json", "d16cdbc2aa11792799d7758ee161c33e3a59691ce2b1482310c06f1e8892150b")
    require(
        E06 / "method-registry.json", read_json(E06 / "lock.json")["hashes"]["method-registry.json"]
    )
    registry = read_json(E06 / "method-registry.json")
    byid = {m["method"]: m for m in registry["methods"]}
    out = {}
    for tier, names in enumerate(C["tiers"], 1):
        for key in names:
            alias, spp = key.split("@")
            alias = alias.replace("rgb/", "oidn-rgb/")
            matched = "/k" in alias
            if matched:
                alias = "matched/" + alias
            m = byid[registry["aliases"][alias]]
            role = "core" if tier <= 3 else "option"
            assert m["model"] in ("none", "frozen", "oidn", "oidn-rgb")
            if m["model"] == "frozen":
                assert m["sigma_255"] == C["sigma_255"] and m["conditioning"] == "uniform"
            if matched:
                assert m["rho"] == C["rho"][m["model"]] and m["step"] in (2, 8)
                assert m["alpha"] == (C["alpha"] if m["solver"] == "firefly" else 0)
            out[key] = dict(
                m,
                key=key,
                alias=alias,
                spp=int(spp),
                role=role,
                tier=tier,
                mode="stack" if matched else "native",
                guides=m["model"] == "oidn",
            )
            if m["solver"] == "scalar":
                control = key.replace("/scalar@", "/batched@")
                out[control] = dict(out[key], role="control", mode="native", key=control)
    assert len(out) == 28
    return out


def keys_for(methods, level):
    """List methods admitted up to the requested workload level."""
    return sorted(k for k, m in methods.items() if m["tier"] <= level)


def design_draws():
    """Every seed is assigned exactly once. Method, step and timed repetitions reuse a list."""
    cursor = C["fresh_seed_start"]
    draws = {}

    def add(label, spp, mode):
        """Reserve a distinct seed range for the named acquisition."""
        nonlocal cursor
        # The stack exposes individual rays for statistics. Native controls ask the renderer to
        # average a batch under each seed.
        count = spp if mode == "stack" else max(1, spp // C["native_batch"])
        assert label not in draws and spp % count == 0
        draws[label] = list(range(cursor, cursor + count))
        cursor += count

    for pid in PARENTS:
        for r in (*REPS, 0):  # 0 is the discarded warmup
            for spp in (8, 16, 32, 64, 128):
                for mode in ("native", "stack") if spp in (8, 32) else ("native",):
                    add(f"{pid}/{r}/{spp}/{mode}", spp, mode)
    for pid in (*C["historical"], *PARENTS):
        for r in ("heat", "pilot"):
            for spp in (8, 16, 32, 64, 128):
                for mode in ("native", "stack") if spp in (8, 32) else ("native",):
                    add(f"{pid}/{r}/{spp}/{mode}", spp, mode)
    add("common-anchor", 8, "native")
    assert cursor < 30000000
    return draws


def schedule(methods):
    """Generate a repeatable sequence of scene and render-seed blocks."""
    rng = np.random.default_rng(C["seed"])
    # Cost pilots cover these first two parents. Include them early to limit extrapolation.
    first = rng.permutation(C["pilot_cost"]).tolist()
    order = first + rng.permutation([p for p in PARENTS if p not in first]).tolist()
    blocks = []
    for p in order:
        for r in rng.permutation(REPS).tolist():
            rounds = [rng.permutation(sorted(methods)).tolist() for _ in REPS]
            blocks.append(dict(id=f"{len(blocks):02d}-{p}-r{r}", parent=p, repeat=r, rounds=rounds))
    return blocks


def check_files():
    """Validate source files, original records and the render dataset plan."""
    old, spec, run = load_original()
    disk = {}

    def keep(path, expected=None):
        """Store the checked file digest under its portable path."""
        disk[path.as_posix()] = require(path, expected) if expected else sha256(path)

    for file in (
        ORIGINAL / "execution-plan.json",
        ORIGINAL / "design.json",
        ORIGINAL / "run.json",
        ORIGINAL / "summary.csv",
        ORIGINAL / "effects.csv",
        ORIGINAL / "quality.csv",
        ORIGINAL / "RESULTS.md",
        ORIGINAL.parent / "HANDOFF.md",
        ORIGINAL / "fixture.json",
    ):
        keep(file, read_json(ORIGINAL / "closeout.json")["files"][file.as_posix()])
    keep(FIXTURE, read_json(ORIGINAL / "fixture.json")["sha256"])
    keep(LLVM, LLVM_SHA)
    keep(FFD, spec["models"]["frozen"])
    keep(E06 / "run.json", "8c077ba48657dff9060bf96e0ec752a3be13b8bdfbd3cca3c51bddef9879f938")
    oidn = read_json(E06 / "run.json")["backend"]["assets"]["oidn"]
    for file, h in oidn["dlls"].items():
        if Path(file).name in (
            "OpenImageDenoise.dll",
            "OpenImageDenoise_core.dll",
            "OpenImageDenoise_device_cpu.dll",
            "tbb12.dll",
        ):
            keep(Path(file), h)
    keep(OIDN_LIB, oidn["sha256"])
    for f in (E06 / "lock.json", E06 / "method-registry.json", CONF, E05 / "split-seeds.json"):
        keep(f)
    keep(ROOT / "dataset.json", "e84c3b03cd6f7c6be81a6e91930a470eb48b320969165649ace4332449999edf")
    plan = read_json(E05 / "split-seeds.json")
    assert canonical(plan) == read_json(ROOT / "dataset.json")["plan_sha256"]
    assert sources() == plan["code"] == run["renderer"]
    assert audit_recipe(plan) == spec["recipes"]
    # Reserved range accounting uses E05 seed metadata alone. No sealed files or directories.
    assert plan["config"]["e07_reserved"] == [20000000, 30000000]
    assert all(
        start + n <= 20000000 for entry in plan["parents"] for start, n in entry["seeds"].values()
    )
    assert all(
        seed < C["fresh_seed_start"]
        for draw in old["seeds"].values()
        for modes in draw.values()
        for seq in modes.values()
        for seed in seq
    )
    for name, h in spec["meshes"].items():
        keep(ROOT / "assets" / name, h)
    for pid in PARENTS:
        entry = run["inputs"][pid]
        assert (
            entry["split"] == "audit-v2"
            and entry["reference_spp"] == 4096
            and not entry["unresolved"]
        )
        assert entry["recipe_sha256"] == canonical(spec["recipes"][pid])
        assert entry["camera"] == spec["recipes"][pid]["camera"]
        keep(ROOT / entry["manifest"], entry["manifest_sha256"])
        meta = read_json(ROOT / entry["manifest"])
        assert (meta["rr_depth"], meta["depth"], meta["exposure"]) == (5, 12, 1)
        for i in (1, 2):
            name = filename(0, i)
            keep(ROOT / "audit-v2" / pid / name, entry["files"][name])
    for pid, h in spec["pilot"].items():
        folder = HIST_ROOT / pid
        keep(folder / "manifest.json", h["manifest"])
        meta = read_json(folder / "manifest.json")
        assert meta["settings"]["layout"] == h["layout"]
        keep(source_file("scenes.py"), meta["settings"]["versions"]["scene_source_sha256"])
        for record in meta["records"]:
            keep(folder / record["file"], record["sha256"])
    for name in SOURCE_NAMES:
        keep(source_file(name + ".py"))
    require(source_file("e07_worker.py"), old["worker_sha256"])
    return disk


def verify_design():
    """Require the current method registry and configuration to match the design."""
    record = read_json(RUN)
    require(DESIGN, record["design_sha256"])
    for path, h in record["inputs"].items():
        require(Path(path), h)
    spec = read_json(DESIGN)
    assert spec["config"] == C and spec["methods"] == registry()
    assert spec["draws"] == design_draws() and spec["blocks"] == schedule(spec["methods"])
    return spec


def prepare():
    """Create or validate the local CPU design without running inference."""
    assert __debug__ and C["threads"] == 8 and C["resolution"] == 256
    if RUN.exists():
        verify_design()
        print("Verified previously prepared design", sha256(DESIGN))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    inputs = check_files()
    methods = registry()
    spec = dict(
        config=C,
        methods=methods,
        draws=design_draws(),
        blocks=schedule(methods),
        rules=RENDER_RULES,
        original_plan=ORIG_PLAN,
        tiers={str(i): keys_for(methods, i) for i in range(1, 7)},
    )
    h = immutable(DESIGN, spec)
    dirty = git("status", "--short", "--branch").splitlines()
    files = [
        p
        for p in [
            ROAD,
            CONF,
            *Path(__file__).parent.glob("cpu*.py"),
            *Path("tests/studies/rendering_cost").glob("test_cpu*.py"),
        ]
        if p.is_file()
    ]
    commands = [
        "python -m admmdenoising.studies.rendering_cost.cpu_" + s
        for s in ("plan", "pilot", "run", "analysis", "verify", "figures")
    ]
    record = dict(
        id=C["id"],
        base=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        dirty=dirty,
        source_and_shared_at_start={p.as_posix(): sha256(p) for p in files},
        start=C["start_utc"],
        prepared=clock_state(),
        config=C,
        commands=commands,
        versions={
            p: md.version(p) for p in ("torch", "mitsuba", "drjit", "numpy", "psutil", "matplotlib")
        },
        inputs=inputs,
        design_sha256=h,
        platform=platform.platform(),
        python=sys.version,
        sealed_access="No test-v2 bundle or directory read. Range check on the E05 seed plan only.",
        expected_core=dict(configurations=17, predictions=510, timed=1530, scores=1530),
        optional_per_pair=dict(configurations=2, predictions=60, timed=180, scores=180),
    )
    immutable(RUN, record)
    print("Verified", len(inputs), "assets. Frozen candidate design", h, clock_state(), flush=True)


if __name__ == "__main__":
    prepare()
