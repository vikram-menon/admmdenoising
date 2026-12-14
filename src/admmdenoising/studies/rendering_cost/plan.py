"""Offline, split-restricted preparation for the same-day E07 run."""

import csv
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import git as git
from admmdenoising.core.experiment_data import now as now
from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.data import REPORT as E05
from admmdenoising.studies.pooled_variance.data import (
    ROOT,
    canonical,
    check,
    filename,
    immutable,
    seeds,
    sources,
)

CONFIG = Path("configs/protocols/rendering_cost.json")
C = read_json(CONFIG)
E06 = Path("results/records/denoiser_transfer")
OUT = Path("results/records/rendering_cost")
ART = Path("artifacts/training/followups/E07") / C["id"]
SRC = Path("src/admmdenoising")
STOP = datetime.fromisoformat(C["end_utc"]) - timedelta(minutes=C["closeout_minutes"])
ASSETS = {
    "frozen": Path("artifacts/dependencies/ffdnet_color.pth"),
    "1k-spatial": Path("artifacts/training/full-frame/colab-a100/latest.pt"),
    "drunet": Path("artifacts/training/followups/E06/drunet_color.pth"),
}


def checkpoint():
    """Report the time and resources left for the staged run."""
    return dict(
        utc=now(),
        free_gib=shutil.disk_usage(".").free / 2**30,
        work_seconds=(STOP - datetime.now(timezone.utc)).total_seconds(),
    )


def require(p, h):
    """Reject an input whose file digest differs from the recorded value."""
    if sha256(p) != h:
        raise ValueError(f"Hash mismatch {p}")
    return h


def digest(x):
    """Hash the contiguous image bytes for comparison with a worker export."""
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def roster():
    """Enumerate raw, direct and iterative pipelines at their prescribed budgets."""
    require(E06 / "lock.json", "d16cdbc2aa11792799d7758ee161c33e3a59691ce2b1482310c06f1e8892150b")
    require(
        E06 / "method-registry.json", read_json(E06 / "lock.json")["hashes"]["method-registry.json"]
    )
    reg = read_json(E06 / "method-registry.json")
    byid = {m["method"]: m for m in reg["methods"]}
    result = {}
    for stage, names in C["stages"].items():
        for name in names:
            alias = name.split(":")[0]
            method = byid[reg["aliases"][alias]]
            for spp in [int(name.split(":")[1])] if ":" in name else [8, 32]:
                key = f"{alias}@{spp}"
                assert key not in result
                stack = method["step"] == 8 or method["model"] == "1k-spatial"
                result[key] = dict(
                    **method,
                    alias=alias,
                    spp=spp,
                    stage=stage,
                    mode="stack" if stack else "native",
                    guides=method["conditioning"] == "guides" or method["solver"] == "pooled",
                )
    assert len(result) == 35
    return result


def schedule(methods):
    """Interleave the method trials in reproducible scene and seed blocks."""
    rng = np.random.default_rng(C["seed"])
    blocks = []
    for stage in C["stages"]:
        points = [k for k, v in methods.items() if v["stage"] == stage]
        for parent in rng.permutation(C["parents"]).tolist():
            jobs = []
            # Here r identifies an independent render, while rep repeats the timing of the same
            # render. Shuffle methods within each timing round.
            for rep in range(1, 4):
                within = [(k, r, rep) for k in points for r in C["repeats"]]
                rng.shuffle(within)
                jobs.extend(within)
            blocks.append(
                dict(
                    id=f"{len(blocks):02d}-{stage}-{parent}", stage=stage, parent=parent, jobs=jobs
                )
            )
    assert sum(len(b["jobs"]) for b in blocks) == 3150
    return blocks


def audit_recipe(plan):
    """Limit render recipes to the permitted audit parents."""
    approved = [r for r in plan["parents"] if r["split"] == "audit-v2"]
    first = sorted(
        min(r["id"] for r in approved if r["family"] == f) for f in {p["family"] for p in approved}
    )
    assert first == C["parents"] and len(first) == 10
    return {v["id"]: v for v in approved if v["id"] in first}


def draw_plan(recipes):
    """Assign acquisition seeds by scene, budget and independent repetition."""
    base = C["native_seed_base"]
    draws = {}
    for pid, rec in recipes.items():
        assert rec["split"] == "audit-v2" and pid in C["parents"]
        draws[pid] = {}
        for spp in (8, 32, 64, 128, 256):
            for r in C["repeats"]:
                n = max(1, spp // C["native_batch_max"])
                spec = {"native": list(range(base, base + n))}
                base += n
                if spp <= 32:
                    spec["stack"] = seeds(rec, spp, r)
                draws[pid][f"{spp}-{r}"] = spec
    assert base == 20000270
    return draws


def prepare():
    """Check prior evidence and stage the reference-free worker design."""
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    assert __debug__
    require(
        ROOT / "dataset.json", "e84c3b03cd6f7c6be81a6e91930a470eb48b320969165649ace4332449999edf"
    )
    require(
        E05 / "checksums.csv", "5ee3c00df740f2d209f3e73a83ae9d92d7ef5a30fc0308e7138a0bb8256b52c3"
    )
    require(E06 / "run.json", "8c077ba48657dff9060bf96e0ec752a3be13b8bdfbd3cca3c51bddef9879f938")
    assets = read_json(E06 / "run.json")["backend"]["assets"]
    drunet = read_json(Path("configs/protocols/denoiser_transfer.json"))["drunet_sha256"]
    models = {
        m: require(p, drunet if m == "drunet" else assets[m]["sha256"]) for m, p in ASSETS.items()
    }
    require(Path(assets["oidn"]["path"]), assets["oidn"]["sha256"])
    methods = roster()
    plan = read_json(E05 / "split-seeds.json")
    db = read_json(ROOT / "dataset.json")
    assert canonical(plan) == db["plan_sha256"] and sources() == plan["code"]
    assert plan["config"]["e07_reserved"] == [20000000, 30000000]
    # Check *reserved* ranges in metadata, including unused extensions. No sealed bundle access.
    seen = set()
    for p in plan["parents"]:
        for start, count in p["seeds"].values():
            rg = set(range(start, start + count))
            assert not seen.intersection(rg) and max(rg) < C["native_seed_base"]
            seen.update(rg)
    recipes = audit_recipe(plan)
    draws = draw_plan(recipes)
    files = {}
    meshes = {}
    for pid, rec in recipes.items():
        assert rec["split"] == "audit-v2" and pid == rec["parent"] == rec["id"]
        folder = ROOT / "audit-v2" / pid
        item = next(v for v in db["layouts"] if v["id"] == pid)
        assert check(folder, rec, plan["code"]) == item
        assert not item["unresolved"]
        meta = read_json(folder / "manifest.json")
        assert meta["depth"] == 12 and meta["rr_depth"] == 5 and meta["exposure"] == 1
        files[pid] = dict(**item, recipe_sha256=canonical(rec), camera=rec["camera"])
        for part in rec.get("parts", []):
            meshes[part["file"]] = require(ROOT / "assets" / part["file"], part["hash"])
    legacy = {}
    for pid in C["pilot"]:
        folder = ROOT.parent / "held_out" / pid
        m = read_json(folder / "manifest.json")
        s = m["settings"]
        require(source_file("scenes.py"), s["versions"]["scene_source_sha256"])
        assert s["layout"]["id"] == pid and s["resolution"] == 256
        samples = {}
        for row in m["records"]:
            info = row["identity"]
            if info["kind"] == "input" and info["repeat"] == 1:
                require(folder / row["file"], row["sha256"])
                samples[str(info["spp"])] = dict(seeds=info["seeds"], sha256=row["sha256"])
        legacy[pid] = dict(
            layout=s["layout"],
            scale=s["glossy_light_scale"],
            samples=samples,
            manifest=sha256(folder / "manifest.json"),
        )
    spec = dict(
        config=C,
        methods=methods,
        recipes=recipes,
        meshes=meshes,
        draws=draws,
        pilot=legacy,
        models=models,
        blocks=schedule(methods),
    )
    immutable(OUT / "design.json", spec)
    paths = [
        CONFIG,
        E06 / "lock.json",
        E06 / "method-registry.json",
        E06 / "run.json",
        E05 / "split-seeds.json",
        ROOT / "dataset.json",
        E05 / "checksums.csv",
        OUT / "design.json",
        source_file("e07_plan.py"),
        Path("report/EXPERIMENT_ROADMAP.md"),
        Path("report/followups/E06/HANDOFF.md"),
    ]
    dirty = git("status", "--porcelain", "-uall").splitlines()
    paths += [Path(line[3:]) for line in dirty if Path(line[3:]).is_file()]
    record = dict(
        id=C["id"],
        base=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        command="python -m admmdenoising.studies.rendering_cost.plan",
        local_python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        start=checkpoint(),
        config=C,
        assets=models,
        inputs=files,
        renderer=sources(),
        expected=dict(parents=10, points=35, outputs=1050, timed=3150, quality=3150, blocks=60),
        dirty=dirty,
        hashes={p.as_posix(): sha256(p) for p in paths},
        reserved_v2_seeds=len(seen),
        sealed_access="metadata only",
        inputs_sent="recipes, meshes, checkpoints and a development parity fixture only",
    )
    if not (OUT / "run.json").exists():
        write_json(OUT / "run.json", record)
    else:
        old = read_json(OUT / "run.json")
        for key in ("base", "config", "assets", "inputs", "renderer", "expected"):
            assert old[key] == record[key], key
        require(OUT / "design.json", old["hashes"][(OUT / "design.json").as_posix()])
    print(
        "Verified 10 audit parents, 90 files, 2 historical pilots, 35 settings.",
        checkpoint(),
        flush=True,
    )


def fixture():
    """Reference-free parity fixture with the archived direct outputs from six E06 adapters."""
    layout = "diffuse-loading-bay"
    dev = ROOT / "dev-v2" / layout / "input-08spp-r1.npz"
    methods = roster()
    with np.load(dev, allow_pickle=False) as inp:
        images = {k: inp[k] for k in ("beauty", "albedo", "normal", "depth", "samples")}
    rec = next(
        r
        for r in read_json(E05 / "split-seeds.json")["parents"]
        if r["id"] == layout and r["split"] == "dev-v2"
    )
    images["camera"] = np.asarray(rec["camera"][:2])
    identities = {}
    with gzip.open(E06 / "per-case.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if (
                row["parent"],
                row["split"],
                row["spp"],
                row["repeat"],
                row["reference"],
                row["solver"],
            ) != (layout, "dev-v2", "8", "1", "mean", "single"):
                continue
            model = row["model"]
            key = f"{model}/single@8"
            if key not in methods or row["method"] != methods[key]["method"]:
                continue
            require(dev, row["input_sha256"])
            with np.load(row["prediction"], allow_pickle=False) as data:
                predicted = data[row["array"]]
            assert digest(predicted) == row["prediction_sha256"]
            images["expected_" + model] = predicted
            identities[model] = row["prediction_sha256"]
            if len(identities) == 6:
                break
    assert len(identities) == 6
    dest = ART / "fixture.npz"
    np.savez_compressed(ART / "fixture.pending.npz", **images)
    (ART / "fixture.pending.npz").replace(dest)
    immutable(
        OUT / "fixture.json",
        dict(input=sha256(dev), predictions=identities, dev=dev.as_posix(), sha256=sha256(dest)),
    )
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    prepare()
    fixture()
