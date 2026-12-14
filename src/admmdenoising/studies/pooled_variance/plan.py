"""Validate geometry and PLY assets without rendering. Freeze the split and seed ledger."""

import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import (
    CONFIG,
    INPUTS,
    REPORT,
    ROOT,
    canonical,
    filename,
    immutable,
    index,
    read_json,
    sha256,
    sources,
)
from .scenes import PLANS, build, recipe


def external(name, asset):
    """Verify an external scene asset and prepare its geometry for rendering."""
    import trimesh

    src = ROOT / "assets" / (name + ".glb")
    src.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{name}/glTF-Binary/{name}.glb"
    if not src.exists():
        tmp = src.with_suffix(".pending")
        urllib.request.urlretrieve(url, tmp)
        assert sha256(tmp) == asset[0]
        tmp.replace(src)
    assert sha256(src) == asset[0]
    sc = trimesh.load_scene(src, process=False)
    bound = sc.bounds
    center = bound.mean(0)
    center[1] = bound[0, 1]
    scale = 2.65 / np.ptp(bound, axis=0).max()
    parts = []
    for j, k in enumerate(sorted(sc.geometry)):
        attached = []
        for node in sorted(sc.graph.nodes_geometry):
            transform, key = sc.graph[node]
            if key == k:
                m = sc.geometry[k].copy()
                m.apply_transform(transform)
                m.vertices = (m.vertices - center) * scale
                attached.append(m)
        if not attached:
            continue
        mat = attached[0].visual.material
        col = np.asarray(mat.main_color[:3], float) / 255
        if getattr(mat, "baseColorTexture", None) is not None:
            col = (
                np.array(mat.baseColorTexture.convert("RGB").resize((1, 1)))[0, 0].astype(float)
                / 255
            )
        color = np.clip(col**2.2, 0.04, 0.84)
        rough = float(np.clip(getattr(mat, "roughnessFactor", None) or 0.38, 0.08, 0.65))
        mesh = trimesh.util.concatenate(attached)
        p = src.parent / f"{name}-{j}.ply"
        raw = trimesh.exchange.ply.export_ply(
            mesh, encoding="binary", vertex_normal=True, include_attributes=False
        )
        if p.exists():
            assert p.read_bytes() == raw
        else:
            p.write_bytes(raw)
        parts.append(
            dict(
                file=p.name,
                hash=sha256(p),
                faces=len(mesh.faces),
                color=color.tolist(),
                roughness=rough,
            )
        )
    return dict(
        parts=parts,
        asset_sha256=asset[0],
        source=url,
        attribution=asset[1:],
        scale=float(scale),
        origin=center.tolist(),
    )


def allocate(recipes, cfg):
    """Allocate disjoint input and reference seed ranges in reproducible split order."""
    cursor = cfg["seed_start"]
    items = sorted(recipes, key=lambda w: (w["split"], w["parent"], w["id"]))
    for r in items:
        slots = {}
        for spp, rep in INPUTS + [(0, 1), (0, 2)]:
            # Reserve all 256 reference batches in advance so extending one scene cannot move
            # another scene's seeds.
            count = spp or 256
            slots[filename(spp, rep)] = [cursor, count]
            cursor += count
        r["seeds"] = slots
    assert cursor < cfg["e07_reserved"][0] < cfg["e07_reserved"][1] <= cfg["future_reserved"][0]
    assert cfg["future_reserved"][1] < 2**32
    return items, cursor


def geometry(scene, parts=()):
    # Camera, material and radiance are deliberately absent. PLY hashes identify assemblies.
    """Fingerprint geometry and mesh contents independently of the rendered colors."""
    descriptors = []
    for ob in scene.values():
        if not isinstance(ob, dict) or ob.get("type") not in ("cube", "rectangle", "sphere", "ply"):
            continue
        if ob["type"] == "ply":
            descriptors.append(["ply", Path(ob["filename"]).name])
        elif ob["type"] == "sphere":
            descriptors.append(["sphere", ob["center"], ob["radius"]])
        else:
            descriptors.append(
                [ob["type"], np.asarray(ob["to_world"].matrix, dtype=float).round(5).tolist()]
            )
    return canonical([sorted(descriptors, key=str), [part["hash"] for part in parts]])


def plan():
    """Construct the scene split and check it against earlier layouts."""
    import mitsuba as mi
    import trimesh

    from admmdenoising.rendering.scenes import layouts, scene_dict

    mi.set_variant("scalar_rgb")  # scene loading only, no local mi.render
    cfg = read_json(CONFIG)
    rng = np.random.default_rng(cfg["split_seed"])
    v1 = {r["id"]: geometry(scene_dict(mi, r, 256)) for r in layouts()}
    legacy = read_json(ROOT.parent / "dataset.json")
    assert set(v1) == {r["id"] for r in legacy["layouts"]}
    high = 0
    for row in legacy["layouts"]:
        m = read_json(ROOT.parent / row["manifest"])
        high = max(high, max(max(r["identity"]["seeds"]) for r in m["records"]))
    assert high < cfg["seed_start"]
    records = []
    for family, values in PLANS.items():
        order = rng.permutation(len(values))
        ndev = 2 if family in ("glossy", "indirect") else 1
        groups = (
            (["train-v2"] * 5 + ["dev-v2"] * ndev if len(values) > 4 else [])
            + ["audit-v2"] * 2
            + ["test-v2"] * 2
        )
        for split, j in zip(groups, order, strict=True):
            r = recipe(family, int(j))
            r.update(split=split, resolution=256)
            if r["mesh"]:
                r.update(external(r["mesh"], cfg["assets"][r["mesh"]]))
            else:
                r["asset_sha256"] = canonical(r["shapes"])
            scene = build(mi, r, ROOT / "assets")
            r["geometry"] = geometry(scene, r.get("parts", []))
            parsed = mi.load_dict(scene)
            assert parsed.sensors()[0].film().crop_size()[0] == 256
            records.append(r)
        print(f"Loaded {len(values)} {family} descriptions", flush=True)
    for k in ("parent", "asset_sha256", "geometry", "id"):
        assert len({r[k] for r in records}) == 90, k
    plans = [r["floor_plan"] for r in records if not r["mesh"]]
    assert len(set(plans)) == len(plans) == 86
    assert set(v1.values()).isdisjoint(r["geometry"] for r in records)
    assert Counter(r["split"] for r in records) == cfg["expected"]
    parents, end = allocate(records, cfg)
    return dict(
        version="v2",
        config=cfg,
        config_sha256=sha256(CONFIG),
        code=sources(),
        parents=parents,
        loader={"mitsuba": mi.__version__, "trimesh": trimesh.__version__, "numpy": np.__version__},
        v1_geometry=v1,
        v1_max_seed=high,
        v1_sha256=sha256(ROOT.parent / "dataset.json"),
        seed_end_exclusive=end,
        seed_order="split/parent/layout/resolution/input then reference/spp/repeat/index. [start,count]. Last 192 of 256 slots per reference reserved for QA extensions.",
        strata={
            s: dict(Counter(r["family"] for r in parents if r["split"] == s))
            for s in cfg["expected"]
        },
    )


def main():
    """Write the validated split, sampling plan and supporting audit evidence."""
    assert __debug__
    if shutil.disk_usage(".").free < 12 * 2**30:
        raise ValueError("Insufficient disk space for renders")
    master = plan()
    fp = immutable(REPORT / "split-seeds.json", master)
    test = [r for r in master["parents"] if r["split"] == "test-v2"]
    immutable(REPORT / "reserved-plan.json", dict(sha256=canonical(test), count=len(test)))
    inventory = index(master)
    audit = REPORT / "run.json"
    if not audit.exists():
        dirty = subprocess.check_output(
            ["git", "ls-files", "--modified", "--others", "--exclude-standard"], text=True
        )
        paths = [Path(p) for p in dirty.splitlines() if Path(p).is_file()]
        paths += list(Path(__file__).parent.glob("*.py"))
        immutable(
            audit,
            dict(
                id=master["config"]["id"],
                utc=datetime.now(timezone.utc).isoformat(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty_files={p.as_posix(): sha256(p) for p in paths},
                plan_sha256=fp,
                env=[platform.platform(), sys.version, os.cpu_count()],
                dependencies=master["loader"],
                free_bytes=shutil.disk_usage(".").free,
                expected_inputs=540,
                expected_references=180,
                expected_layouts=90,
                method_cases={"dev-v2": 60, "audit-v2": 120},
                local_threads=8,
                timing="Colab wall includes setup, reference extensions, transfer and validation. Per-record seconds exclude compression. Local trajectories timed separately.",
                preflight={"legacy_observations": 102, "archived_score_rows": 192, "tests": 38},
                command="python -m admmdenoising.studies.pooled_variance.plan",
                renderer=master["config"]["renderer"],
            ),
        )
    assert read_json(audit)["plan_sha256"] == fp
    print(fp, master["strata"], len(inventory), "verified")
    print([r["id"] for r in master["parents"] if r["split"] == "dev-v2"])


if __name__ == "__main__":
    main()
