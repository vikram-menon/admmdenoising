"""E04 reduction and immutable selection. Only development A is used here."""

import csv
from collections import defaultdict
from statistics import fmean

import numpy as np

from admmdenoising.core.experiment_data import sha256
from admmdenoising.core.metrics import rms
from admmdenoising.studies.sample_statistics.run import frozen, read_case

from .methods import MODELS, design


def write_csv(path, rows):
    """Publish a completed CSV by replacing its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def grouped(rows, *fields):
    """Index rows by the requested fields while retaining all repeats."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def balance(rows, field):
    """Average repeats, then budgets, then scenes with equal weight at each level."""
    values = defaultdict(list)
    for (scene, _), block in grouped(rows, "parent_scene", "spp").items():
        usable = [float(r[field]) for r in block if r[field] not in (None, "")]
        if usable:
            values[scene].append(fmean(usable))
    return fmean(fmean(v) for v in values.values()) if values else None


def pick(options, tol):
    """Resolve near-ties among eligible methods by call count, runtime and ID."""
    eligible = [r for r in options if r["eligible"]]
    floor = min(r["q"] for r in eligible)
    return min(
        (r for r in eligible if r["q"] <= floor + tol),
        key=lambda r: (r["calls"], r["total_s"], r["method"]),
    )["method"]


def select(rows, cfg):
    """Choose preprocessing settings using only development scores against reference A."""
    assert all(r["split"] == "development" and r["reference"] == "A" for r in rows)
    keys = {(r["case"], r["method"]) for r in rows}
    assert len(keys) == len(rows)
    inventory = {r["case"]: r["spp"] for r in rows}
    assert len(inventory) == 18
    assert keys == {(c, t["method"]) for c, n in inventory.items() for t in design(cfg, n)}
    sweep = []
    for (name,), group in grouped(rows, "method").items():
        r = group[0]
        metadata = {k: r[k] for k in ("method", "model", "prep_family", "preprocessing", "calls")}
        sweep.append(
            dict(
                **metadata,
                n=len(group),
                eligible=len(group) == 18
                and all(x["status"] == "ok" and x["q"] is not None for x in group),
                **{f: balance(group, f) for f in ("q", "rgb_rmse", "total_s")},
            )
        )
    by_name = {x["method"]: x for x in sweep}
    choices = {}
    for model in (*MODELS, "none"):
        subset = [r for r in sweep if r["model"] == model and r["prep_family"]]
        winners = {
            family: pick(group, cfg["tie_q"])
            for (family,), group in grouped(subset, "prep_family").items()
        }
        assert len(winners) == 5
        choices[model] = dict(
            family=winners, overall=pick([by_name[w] for w in winners.values()], cfg["tie_q"])
        )
    competitive = {}
    for pool in ("all", "one-call"):
        options = [r for r in sweep if r["eligible"] and (pool == "all" or r["calls"] == 1)]
        bound = min(r["q"] for r in options) * (1 + cfg["competitive_fraction"])
        inside = sorted(
            [r for r in options if r["q"] <= bound], key=lambda r: (r["total_s"], r["method"])
        )
        competitive[pool] = dict(
            bound=bound, fastest=inside[0]["method"], inside=[r["method"] for r in inside]
        )
    return dict(choices=choices, competitive=competitive, grid=sweep)


def lock(plan, run_hash, artifact, report, inventory):
    """Freeze development choices with the input inventory and supporting receipts."""
    rows, receipts = [], {}
    for case, info in inventory:
        if info["split"] != "development":
            continue
        folder = artifact / case.key
        record = read_case(folder)
        assert record["metadata"]["run_sha256"] == run_hash
        assert (
            record["metadata"]["case"] == case.key and record["metadata"]["split"] == "development"
        )
        receipts[case.key] = sha256(folder / "receipt.json")
        a = case.reference().astype(float)
        with np.load(folder / "arrays.npz") as images:
            # Use the unprocessed frame as the denominator for every variant. Renormalizing by each
            # variant would hide part of the preprocessing effect.
            raw = rms(images["raw"] - a)
            for row in record["rows"]:
                error = rms(images[row["method"]] - a)
                rows.append(
                    dict(
                        **row,
                        case=case.key,
                        parent_scene=case.layout,
                        split="development",
                        spp=case.spp,
                        reference="A",
                        rgb_rmse=error,
                        q=error / raw if raw else None,
                    )
                )
    result = select(rows, plan["config"])
    sel = frozen(
        report / "selection.json",
        dict(
            run_sha256=run_hash,
            reference="A",
            split="development",
            rule=plan["selection"],
            **result,
        ),
    )
    frozen(
        report / "lock.json", dict(run_sha256=run_hash, selection_sha256=sel, dev_receipts=receipts)
    )
    print("Frozen", sel, result["choices"], result["competitive"])
