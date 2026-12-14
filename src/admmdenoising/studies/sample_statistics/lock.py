"""Select from development A only, sealing both decision files before legacy."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256

from .design import design
from .run import frozen, key, paths, read_case


def price(rec, row):
    """Charge the setup, map and solver time used by an individual method."""
    stats = rec["conditioning"][row["group"]]
    shared = rec["score_times"]["historical"]
    needs_c = row["conditioning"] not in ("guides", "uniform")
    map_sec = row["map_seconds"] + row["weight_seconds"]
    sk = row["score"] or ""
    already_paid = (
        sk
        in (
            "firefly",
            "variance",
            "pooled-relative",
            "variance-firefly",
            "firefly-times-disagreement",
        )
        or sk.startswith("sparse-")
        or row["penalty"].startswith("rank-")
    )
    if needs_c and not already_paid:
        map_sec += shared
    return stats["setup"] + stats["construction"] + map_sec + row["solver_seconds"]


def balanced(rows, metric):
    """Average repeat scores inside each scene and sample budget."""
    scene = defaultdict(lambda: defaultdict(list))
    for r in rows:
        scene[r["layout"]][r["spp"]].append(r[metric])
    assert len(scene) == 3 and all(
        sorted(s) == [8, 32] and all(len(v) == 3 for v in s.values()) for s in scene.values()
    )
    return float(np.mean([np.mean([np.mean(v) for v in s.values()]) for s in scene.values()]))


def ranking(names, stats):
    """Order candidates with the declared numerical tie rule."""
    remaining = set(names)
    order = []
    while remaining:
        best = min(stats[k]["q"] for k in remaining)
        tied = [k for k in remaining if stats[k]["q"] <= best + 1e-7]
        first = min(tied, key=lambda k: (stats[k]["calls"], stats[k]["seconds"], k))
        remaining.remove(first)
        order.append(first)
    return order


def choices(stats, est):
    """Choose the estimator and strength settings to carry into replay."""
    groups = {}
    for direction in ("centered", "one-sided"):
        groups[direction] = ranking(
            [f"sparse-{direction}-{p}" for p in est["sparse_percent"]], stats
        )
    # Only the best threshold from each sparse family competes
    # with the native estimators in the final ranking.
    candidates = [*est["native"], *(v[0] for v in groups.values())]
    ranked = ranking(candidates, stats)
    return dict(
        sparse_rank=groups,
        rank=ranked,
        winner=ranked[0],
        measurements=stats,
        split_controls=["scalar", "firefly", "scalar-plus2", "firefly-plus2"],
    )


def select(run):
    """Use development observations to seal the decisions before legacy scoring."""
    art, rep = paths(run)
    h, eh = sha256(rep / "run.json"), sha256(rep / "estimators/manifest.json")
    plan = read_json(rep / "run.json")
    expected = sorted(design(plan, "development"))
    receipts, scores = {}, defaultdict(lambda: defaultdict(list))
    for e in plan["cases"]:
        if e["split"] != "development":
            continue
        folder = art / "estimators" / e["case"]
        rec = read_case(folder)
        assert rec["metadata"]["run_sha256"] == h and sorted(map(key, rec["rows"])) == expected
        receipts[e["case"]] = sha256(folder / "receipt.json")
        from admmdenoising.studies.pilot_checkpoints.run import require_hash

        for f in (e["references"]["A"], dict(path=e["input_path"], sha256=e["input_sha256"])):
            require_hash(Path(f["path"]), f["sha256"])
        with np.load(e["references"]["A"]["path"]) as src:
            target = src["beauty"].astype(float)
        with np.load(e["input_path"]) as src:
            denom = float(np.sqrt(np.mean((src["beauty"] - target) ** 2)))
        assert denom > 0
        cache = {}
        with np.load(folder / "arrays.npz") as arrays:
            for row in rec["rows"]:
                assert not row["uses_reference"]
                sec, sid, name, pid = (row[k] for k in ("section", "setting", "control", "pid"))
                if pid not in cache:
                    cache[pid] = float(np.sqrt(np.mean((arrays[pid] - target) ** 2)))
                scores[sec, sid][name].append(
                    dict(
                        layout=e["layout"],
                        spp=e["spp"],
                        q=cache[pid] / denom,
                        rgb_rmse=cache[pid],
                        seconds=price(rec, row),
                        calls=row["step"] + (2 if row["score"] == "split-advantage" else 0),
                    )
                )
    assert len(receipts) == 18
    rule = "Balanced development A q, tie within 1e-7 by calls, inclusive measured seconds, stable ID (W then C for grid)."
    common = dict(
        run_sha256=h,
        split="development",
        reference="A",
        n=18,
        rule=rule,
        source_sha256=sha256(Path(__file__)),
    )
    estimators, strength, conditioning = {}, {}, {}
    for (sec, sid), data in scores.items():
        stats = {
            name: dict(
                calls=rows[0]["calls"],
                **{m: balanced(rows, m) for m in ("q", "rgb_rmse", "seconds")},
            )
            for name, rows in data.items()
        }
        if sec == "estimators":
            assert len(stats) == 44
            estimators[sid] = choices(stats, plan["estimators"])
        if sec == "strength":
            ranked = ranking([name for name in stats if name.startswith("w")], stats)
            w, c = ranked[0].split("-")
            strength[sid] = dict(
                rank=ranked,
                winner=ranked[0],
                alpha_w=float(w[1:]),
                alpha_c=float(c[1:]),
                measurements=stats,
            )
        if sec == "conditioning":
            regular = [n for n in stats if "shuffle" not in n]
            ranks = {
                k: ranking([n for n in regular if n.endswith("_" + k)], stats)
                for k in ("direct", "scalar", "firefly")
            }
            conditioning[sid] = dict(rank_by_solver=ranks, measurements=stats)
    assert (len(estimators), len(strength), len(conditioning)) == (9, 4, 6)
    hashes = {}
    hashes["estimators/selection.json"] = frozen(
        rep / "estimators/selection.json", dict(**common, settings=estimators, manifest_sha256=eh)
    )
    hashes["selection.json"] = frozen(
        rep / "selection.json",
        dict(
            **common,
            strength=strength,
            conditioning=conditioning,
            estimator_selection_sha256=hashes["estimators/selection.json"],
        ),
    )
    frozen(
        rep / "lock.json",
        dict(run_sha256=h, manifest_sha256=eh, hashes=hashes, dev_receipts=receipts),
    )
    print("Locked before legacy", hashes)
    print("Estimators", {k: v["winner"] for k, v in estimators.items()})
    print("Strength", {k: v["winner"] for k, v in strength.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    select(parser.parse_args().run_id)
