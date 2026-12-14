"""Dev-only matched controls, sensitivity checks and support-aware lock."""

import argparse
import csv
import gzip
import io
from collections import Counter
from pathlib import Path

from .adapters import backend
from .design import design, subset
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    ID,
    LOCAL,
    PREV,
    REPORT,
    canonical,
    cases,
    immutable,
    now,
    read_json,
    require,
    save_csv,
    sha256,
    verify_lock,
)
from .registry import capabilities, extend, select
from .run import read_case, run_stage, summarize

STAGES = REPORT / "stages"


def ready(models):
    """Load the completed development decisions for the requested models."""
    return {m: read_json(STAGES / f"{m}-selection.json") for m in models}


def match(m, n=1):
    """Build matched runs from the selected settings, including OIDN guide controls."""
    selected = [] if m == "none" else ([m, "oidn"] if m == "oidn-rgb" else [m])
    registry = subset(ready(selected), m)
    with backend(m) as (state, _):
        run_stage(m, "matched", registry, state, n)


def rows_for(model, stage, arrays=False):
    """Yield validated case records and their folders for one execution stage."""
    root = STAGES / f"{model}-{stage}"
    manifest = read_json(root.with_suffix(".json"))
    path = root.with_name(root.name + "-plan.json")
    require(path, manifest["plan"])
    spec = read_json(path)
    assert spec["split"] == (AUDIT if stage == "locked" else DEV)
    if stage == "locked":
        verify_lock()
        assert spec["lock"] == sha256(REPORT / "lock.json")
    keys = manifest["keys"]
    assert len(keys) == len(set(keys))
    assert (
        set(spec["keys"]) == set(manifest["records"])
        and len(keys) * len(spec["keys"]) == spec["expected"]
    )
    for e in cases(spec["split"]):
        folder = ART / model / stage / e["case"]
        require(folder / "receipt.json", manifest["records"][e["case"]])
        data = read_case(folder, dict(entry=e, schedule_sha256=manifest["plan"]), verify=arrays)
        assert sorted(keys) == sorted(r["method"] for r in data["results"])
        yield e, data, folder


def gzip_rows(path, rows):
    """Publish a compressed table only after all rows have been written."""
    pending = path.with_suffix(".pending")
    with (
        pending.open("wb") as out,
        gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0, compresslevel=4) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as f,
    ):
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    pending.replace(path)


def grid_inputs(models, checks):
    """Gather development grid results and check which stages are complete."""
    for m in models:
        for stage in ("direct", "grid", "boundary"):
            if not (STAGES / f"{m}-{stage}.json").exists():
                assert stage == "boundary"
                continue
            for e, record, _ in rows_for(m, stage, True):
                for row in record["results"]:
                    checks[stage] += 1
                    yield dict(
                        model=m,
                        stage=stage,
                        case=e["case"],
                        method=row["method"],
                        status=row["status"],
                        sha256=row["prediction_sha256"],
                        w_sha256=row["w_sha256"],
                        c_sha256=row["c_sha256"],
                        **{
                            ref + "_" + key: v
                            for ref, values in row["scores"].items()
                            for key, v in values.items()
                        },
                    )


def access(m):
    """Record which guides or samples enter denoising, weighting and preprocessing."""
    s = m["solver"]
    guided = m["model"] == "oidn" or (
        m["model"] == "optix"
        and read_json(REPORT / "optix-support.json")["hardware"]["mode"] == "guided"
    )
    return dict(
        method=m["method"],
        model=m["model"],
        calls=m["step"],
        D_guides=guided,
        W_guides=s in ("pooled", "pool-shuffled", "histogram"),
        samples_C=m["conditioning"] == "spatial",
        samples_W=s
        in ("firefly", "fire-shuffled", "pooled", "pool-shuffled", "histogram", "flat", "blend"),
        samples_preprocessing=s == "gmon",
        raw=True,
        conditioning=m["conditioning"],
        sigma_255=m["sigma_255"],
        alpha_c=0.9 if m["conditioning"] == "spatial" else None,
        solver=s,
        alpha=m["alpha"],
        rho=m["rho"],
        permutation=m["permutation"],
    )


def support(optix, models, registry):
    """Distinguish unsupported hardware from methods eligible for comparison."""
    status = "supported" if optix["supported"] else optix["reason"]
    inventory = capabilities(status)
    plan = read_json(REPORT / "plan.json")
    counts = Counter(v["model"] for v in registry["methods"])
    missing = []
    for r in inventory:
        m = r["model"]
        source = m.split("/")[0]
        profile = plan["estimates"].get(source, {})
        r.update(
            peak_working_set_bytes=profile.get("peak_rss"),
            pilot_filter_seconds=profile.get("median_D_s"),
            backend_setup_seconds=profile.get("setup_s"),
            expected_configurations=counts.get(m, 1),
            expected_dev=60 * counts.get(m, 1),
            expected_audit=120 * counts.get(m, 1),
        )
        if m == "optix" and optix["supported"]:
            hw = optix["hardware"]
            r["d_guides"] = "albedo+sensor normal" if hw["mode"] == "guided" else "none"
            r["engine"] = hw["hardware"]
            r["settings"] = "OptiX HDR / " + hw["abi"]
            r["checkpoint"] = "driver supplied"
        if m in ("optix", "sbmc") and m not in models:
            r.update(expected_configurations=0, expected_dev=0, expected_audit=0)
            for split, n in CFG["splits"].items():
                for k in (1, 2, 4, 8):
                    missing.append(
                        dict(
                            model=m,
                            split=split,
                            k=k,
                            role="standalone" if k == 1 else "loop",
                            grid_cells_if_supported=30 * n
                            if k > 1 and split == DEV and m == "optix"
                            else 0,
                            planned_comparison_cells=n if k == 1 else 10 * n if m == "optix" else 0,
                            observations=n,
                            completed=0,
                            eligible=False,
                            status="unavailable" if k == 1 or m == "optix" else "inapplicable",
                            reason=r["reason"],
                        )
                    )
    save_csv(REPORT / "support.csv", inventory)
    save_csv(REPORT / "unsupported.csv", missing)


def lock():
    """Freeze verified development choices and device support before audit inference."""
    if (REPORT / "lock-sha256.json").exists():
        verify_lock()
        return
    optix = read_json(REPORT / "optix-support.json")
    models = [*LOCAL] + (["optix"] if optix["supported"] else [])
    selected = ready(models)
    registry = design(selected)
    totals = Counter()
    grid = []
    decisions = {}
    for m in models:
        direct = summarize(m, "direct")
        base = summarize(m, "grid")
        # Recompute which grid edges warranted expansion before trusting the recorded winners.
        triggers = extend(base)
        assert triggers == read_json(STAGES / f"{m}-extend.json")
        extra = summarize(m, "boundary") if triggers else []
        assert (
            len(direct) == len(CFG["sigma_255"][m])
            and len(base) == 90
            and len(extra) == 9 * len(triggers)
        )
        assert select(direct + base + extra) == selected[m]
        decisions[m] = dict(extensions=triggers, at_final_edge=selected[m]["remaining_boundary"])
        grid += direct + base + extra
    for m in [*models, "none"]:
        ids = [x["method"] for x in registry["methods"] if x["model"] == m]
        for e, rec, _ in rows_for(m, "matched", True):
            assert sorted(ids) == sorted(v["method"] for v in rec["results"])
            assert all(v["status"] == "ok" for v in rec["results"])
    immutable(REPORT / "selected-by-k.json", selected)
    immutable(
        REPORT / "selection.json",
        dict(direct_and_solver_settings=selected, split=DEV, boundary=decisions),
    )
    immutable(REPORT / "method-registry.json", registry)
    save_csv(REPORT / "input-access.csv", map(access, registry["methods"]))
    save_csv(REPORT / "grid.csv", grid)
    gzip_rows(REPORT / "grid-cases.csv.gz", grid_inputs(models, totals))
    assert sum(totals.values()) == len(grid) * 60
    unsupported = "supported" if optix["supported"] else optix["reason"]
    support(optix, models, registry)
    files = [
        "run.json",
        "cases.json",
        "plan.json",
        "capabilities.csv",
        "support.csv",
        "unsupported.csv",
        "adapter-tests.json",
        "optix-support.json",
        "method-registry.json",
        "input-access.csv",
        "selected-by-k.json",
        "selection.json",
        "grid.csv",
        "grid-cases.csv.gz",
    ]
    files += [
        p.relative_to(REPORT).as_posix()
        for p in STAGES.iterdir()
        if p.is_file() and "-locked" not in p.name
    ]
    verify = {k: sha256(REPORT / k) for k in files}
    assert len(set(registry["aliases"].values())) == len(registry["methods"])
    counts = dict(
        methods=len(registry["methods"]),
        aliases=len(registry["aliases"]),
        comparisons=len(registry["pairs"]),
        grid_rows=totals,
        grid_configurations=len(grid),
        by_model=Counter(m["model"] for m in registry["methods"]),
    )
    for split, n in CFG["splits"].items():
        counts[split] = dict(
            cases=n,
            predictions=n * counts["methods"],
            scores=3 * n * counts["methods"],
            pairs=3 * n * counts["comparisons"],
        )
    plan = dict(
        id=ID,
        utc=now(),
        hashes=verify,
        selection_split=DEV,
        scoring_split=AUDIT,
        primary_k=CFG["primary_k"],
        representatives=CFG["representatives"],
        criterion=CFG["criterion"],
        failure=CFG["failure"],
        bootstrap=CFG["bootstrap"],
        tie=CFG["tie"],
        supported=models,
        excluded={r["model"]: r["reason"] for r in capabilities(unsupported) if r["reason"]},
        policy=read_json(REPORT / "run.json")["input_policy"],
        expected=counts,
        reference="mean",
        primary_contrasts=[k for k, v in registry["pairs"].items() if v["primary"]],
        code={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
    )
    immutable(REPORT / "lock-sha256.json", {"lock.json": immutable(REPORT / "lock.json", plan)})
    print(now(), verify_lock()["expected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=[*LOCAL, "none", "lock"])
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    for m in args.models:
        if m == "lock":
            lock()
        else:
            match(m, args.workers if m == "bm3d" else 1)
