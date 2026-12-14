"""Prepare input-only batches. The full replay schedule uses E05 metadata, never outcomes."""

import sys
import time
from collections import Counter
from pathlib import Path as P

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.data import seeds

from .data import (
    ART,
    AUDIT,
    LIMIT,
    REP,
    ROOT,
    TEST,
    V5,
    V6,
    V7,
    C,
    Reader,
    check,
    digest,
    hashes,
    read,
    rows,
    run,
    sha256,
    state,
    table,
    write,
)
from .infer import REG, TOL, accept, methods, save

GPU_CODE = [
    "e10_worker",
    "e07_worker",
    "e05_scenes",
    "e05_render",
    "e05_data",
    "e05_metrics",
    "weights",
    "experiment_data",
    "e06_adapters",
    "e06_optix",
    "e06_plan",
    "ffdnet",
    "oidn",
]
SOURCES = [source_file(s + ".py") for s in GPU_CODE] + [
    P("configs/protocols/denoiser_transfer.json")
]


def design(split):
    """A complete block on the slow audit volume qualifies the six pipelines. No pilot enters test estimates."""
    assert split in (TEST, AUDIT)
    rule = C["timing"]
    prior = read(V7 / "execution-plan.json")
    rosters = {k: prior["methods"][k] for k in rule["jobs"]}
    assert TOL == prior["config"]["tolerances"]
    assert {m["method"] for m in rosters.values()} <= {m["method"] for m in read(REG)}
    assert [m["mode"] for m in rosters.values()] == [
        "native",
        "native",
        "stack",
        "stack",
        "native",
        "native",
    ]
    pp = [v for v in read(V5 / "split-seeds.json")["parents"] if v["split"] == split]
    ids = sorted(
        min(v["parent"] for v in pp if v["family"] == f) for f in {q["family"] for q in pp}
    )
    assert len(ids) == 10
    if split == AUDIT:
        ids = [p for p in ids if p.startswith("media-")]
        assert len(ids) == 1
    recipes = {p["id"]: p for p in pp if p["id"] in ids}
    meshes = {a["file"]: a["hash"] for v in recipes.values() for a in v.get("parts", [])}
    for fn, h in meshes.items():
        check(ROOT / "assets" / fn, h)
    occupied = {n for pp0 in prior["seeds"].values() for obs in pp0.values() for n in obs["native"]}
    # Reserve the entire E07 high-spp million starting at 22M. Use new native draws within the E05 reserve.
    start = rule["native_seed_start"] + 1_000_000 + (1000 if split == AUDIT else 0)
    native = iter(range(start, start + len(ids) * 6))
    draws = {
        p: {
            f"{s}-{r}": dict(native=[next(native)], stack=seeds(recipes[p], s, r))
            for s in C["spp"]
            for r in C["repeats"]
        }
        for p in ids
    }
    new = {z for d in draws.values() for a in d.values() for z in a["native"]}
    assert len(new) == len(ids) * 6 and new.isdisjoint(occupied) and max(new) < 24_000_000
    rng = np.random.default_rng(rule["order_seed"])
    blocks = []
    for i, p in enumerate(rng.permutation(ids).tolist()):
        jobs = []
        for j in range(1, 4):
            section = [[k, r, j] for k in rule["jobs"] for r in C["repeats"]]
            rng.shuffle(section)
            jobs.extend(section)
        blocks.append(dict(id=f"block-{i:02d}-{p}", parent=p, jobs=jobs))
    assert sum(len(b["jobs"]) for b in blocks) == (540 if split == TEST else 54)
    return dict(
        split=split,
        config=dict(parents=ids, tolerances=TOL),
        recipes=recipes,
        meshes=meshes,
        methods=rosters,
        blocks=blocks,
        seeds=draws,
        worker=sha256(source_file("e07_worker.py")),
        cutoff=LIMIT,
        rule=rule,
        scenes="First lexicographic parent per stratum. Audit feasibility block uses the first media parent only.",
        native_offset="Start 1,000,000 above the configured floor to skip E07 high-spp draws. Add 1000 for audit.",
        models=dict(
            frozen=read(V6 / "run.json")["backend"]["assets"]["frozen"]["sha256"],
            oidn=prior["hardware"]["oidn"],
            optix=prior["hardware"]["optix"],
        ),
    )


def prepare():
    """Prepare separate timing designs for the audit pilot and held-out run."""
    run()
    for split in (AUDIT, TEST):
        spec = design(split)
        write(REP / split / "design.json", spec)
        print(split, spec["config"]["parents"], len(spec["meshes"]), state())


def package(split):
    """Stage only permitted observation inputs after the core predictions are complete."""
    assert time.time() < LIMIT
    data = Reader(split)
    out = REP / split
    assert (out / "core-complete.json").is_file()
    spec = read(out / "design.json")
    assert spec == design(split)
    q = ART / split / "upload"
    q.mkdir(parents=True, exist_ok=True)
    design_records = {
        v["id"]: v for v in read(V5 / "split-seeds.json")["parents"] if v["split"] == split
    }
    policy = dict(
        run=sha256(REP / "run.json"),
        lock=data.lock,
        split=split,
        methods=methods("optix"),
        design=sha256(out / "design.json"),
        code=hashes(
            SOURCES
            + [source_file("e10_gpu.py"), P("scripts/colab_e10.py"), P("scripts/e10_setup.py")]
        ),
    )
    plan = out / "optix-plan.json"
    if not plan.exists():
        write(plan, dict(policy=policy, command=sys.orig_argv, **state()))
    assert read(plan)["policy"] == policy
    payload = []
    for i, e in enumerate(data.cases):
        x = data.load(e)
        cam = design_records[e["parent"]]["camera"][:2]
        path = q / f"input-{i:03d}.npz"
        if not path.exists():
            tmp = path.with_suffix(".pending.npz")
            np.savez_compressed(
                tmp, camera=cam, **{k: x[k] for k in ("beauty", "normal", "albedo")}
            )
            tmp.replace(path)
        # Reopen the staged payload and require exactly the four allowed inputs. Reference images
        # stay on the scoring machine.
        with np.load(path, allow_pickle=False) as p:
            assert (
                set(p) == {"beauty", "albedo", "normal", "camera"} and p["camera"].tolist() == cam
            )
            assert all(np.array_equal(p[k], x[k]) for k in p if k != "camera")
        payload.append(
            dict(
                index=i,
                case=e["case"],
                file=path.name,
                sha256=sha256(path),
                inputs={k: digest(v) for k, v in x.items()},
                camera=cam,
                bytes=path.stat().st_size,
            )
        )
    doc = dict(
        split=split, plan=sha256(plan), lock=data.lock, design=policy["design"], items=payload
    )
    write(out / "upload-index.json", doc)
    print(split, len(payload), sum(v["bytes"] for v in payload), state())


def accept_optix(split):
    """Validate returned OptiX records against hardware, input and parity evidence."""
    data = Reader(split)
    out = REP / split
    root = ART / split
    manifest = read(out / "upload-index.json")
    plan = sha256(out / "optix-plan.json")
    assert manifest["lock"] == data.lock and manifest["plan"] == plan
    (m,) = methods("optix")
    accepted = {}
    errors = []
    audit = (
        {
            v["case"]: v
            for v in rows(REP / "audit-parity-index.csv.gz")
            if v["method"] == m["method"]
        }
        if split == AUDIT
        else {}
    )
    for start in range(0, 120, 20):
        name = f"quality-{start:03d}"
        receipt = read(out / "exports" / (name + ".json"))
        path = root / "exports" / (name + ".npz")
        check(path, receipt["sha256"])
        with np.load(path, allow_pickle=False) as f:
            import json

            doc = json.loads(f["record"].tobytes())
            assert doc["plan"] == plan and doc["lock"] == data.lock and len(doc["records"]) == 20
            assert doc["hardware"]["optix"] == m["checkpoint"] and "T4" in doc["hardware"]["gpu"]
            assert doc["hardware"]["gpu"] == read(REP / AUDIT / "hardware.json")["gpu"]
            for i, z in enumerate(doc["records"], start):
                item = manifest["items"][i]
                e = data.cases[i]
                assert item["index"] == i and e["case"] == item["case"] == z["case"]
                assert z["sha256"] == item["sha256"] and z["repeat_rms"] <= TOL["repeat_rms"]
                image = f[str(i)]
                assert digest(image) == z["prediction_sha256"] and np.isfinite(image).all()
                if audit:
                    h = audit[e["case"]]
                    with np.load(h["prediction"], allow_pickle=False) as prev:
                        original = prev[h["array"]]
                    assert (
                        digest(original) == h["prediction_sha256"]
                        and h["input_digest"] == item["inputs"]["beauty"]
                    )
                    diff = float(np.mean((image.astype(float) - original) ** 2) ** 0.5)
                    assert diff <= TOL["direct_rms"]["optix"]
                    errors.append(diff)
                ins = item["inputs"]
                info = dict(
                    **m,
                    trace=[
                        dict(
                            step=1,
                            denoiser_seconds=z["denoiser_s"],
                            solver_seconds=z["denoiser_s"],
                            negative=0.0,
                            above_white=None,
                            clipped=None,
                        )
                    ],
                    status="ok",
                    input_digest=ins["beauty"],
                    c_sha256=None,
                    w_sha256=None,
                    w_mean=None,
                    guide_digest=ins["normal"] + ":" + ins["albedo"],
                    prediction_sha256=digest(image),
                    total_s=z["total_s"],
                    denoiser_s=z["denoiser_s"],
                    setup_s=z["setup_s"],
                    output_min=float(image.min()),
                    output_max=float(image.max()),
                    above_white_pixels=int((image.max(-1) > 4).sum()),
                )
                folder = root / "optix" / e["case"]
                folder.mkdir(parents=True, exist_ok=True)
                save(folder / "linear.npz", {m["method"]: image})
                r = dict(
                    plan=plan,
                    stage="optix",
                    case=e,
                    inputs=ins,
                    predictions={m["method"]: info},
                    sha256=sha256(folder / "linear.npz"),
                    source=receipt["sha256"],
                    utc=receipt["utc"],
                )
                accepted[e["case"]] = write(folder / "receipt.json", r)
                accept(root, e, "optix", plan)
    assert len(accepted) == 120
    if not (out / "optix-complete.json").exists():
        write(
            out / "optix-complete.json",
            dict(n=120, plan=plan, receipts=accepted, audit_rms=errors, **state()),
        )
    print(split, "verified OptiX", len(accepted), max(errors, default=None), state(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "package":
        package(sys.argv[2])
    elif sys.argv[1] == "verify":
        accept_optix(sys.argv[2])
