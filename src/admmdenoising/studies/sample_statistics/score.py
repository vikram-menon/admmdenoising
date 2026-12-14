"""Score E03 receipts as they become available, isolated from the inference process."""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import scipy

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.paths import source_file
from admmdenoising.studies.pilot_checkpoints.run import require_hash

from .design import design
from .engine import digest
from .lock import price
from .metrics import Scoring, description, diagnostics, shadows, subgroups
from .pilot import archive, comparison
from .run import key, lock_check, paths, read_case


def write_table(path, rows):
    """Replace the destination only after the complete score table has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_table(path):
    """Stream named columns from a score table."""
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


class Cache:
    """Bound memory while repeatedly scoring aliased arrays from the same archive."""

    def __init__(self, path):
        """Open the archive and cache recently decompressed arrays."""
        self.z = np.load(path, allow_pickle=False)
        self.get = lru_cache(maxsize=48)(self.z.__getitem__)

    def __getitem__(self, k):
        """Retrieve a prediction by its physical archive key."""
        return self.get(k)

    def __enter__(self):
        """Share the open archive throughout scoring of this case."""
        return self

    def __exit__(self, *_):
        """Discard cached arrays before closing the archive."""
        self.get.cache_clear()
        self.z.close()


def identities(e):
    """Keep the observation metadata required for score and provenance joins."""
    return {
        k: e[k]
        for k in (
            "split",
            "case",
            "layout",
            "family",
            "parent_scene",
            "resolution",
            "spp",
            "repeat",
            "input_sha256",
        )
    }


def references(e):
    """Verify the selected reference files before constructing scoring targets."""
    out = {}
    for name, src in e["references"].items():
        require_hash(Path(src["path"]), src["sha256"])
        with np.load(src["path"]) as data:
            out[name] = data["beauty"].astype(float)
    out["mean-AB"] = (out["A"] + out["B"]) / 2
    return out


def independent_checks(cache, rec, evs, plan, case, prev, oracle):
    """Reconcile saved aliases, array digests and shared historical controls."""
    hashes = 0
    names = rec["aliases"]
    assert set(cache.z.files) == set(names.values())
    for k in cache.z.files:
        value = cache[k]
        assert digest(value)[:24] == k and np.isfinite(value).all()
        hashes += 1
    parity, checks = [], []
    if not oracle:
        for r in rec["rows"]:
            if r["section"] == "estimators" and r["penalty"] in ("direct", "scalar", "firefly"):
                for ref, ev in evs.items():
                    error = ev.metric.measure(cache[r["pid"]])["rgb_rmse"]
                    val = comparison(plan, case, r, ref, error, prev)
                    if val is not None:
                        parity.append(val)
                        checks.append(
                            dict(
                                case=case,
                                setting=r["setting"],
                                control=r["control"],
                                reference=ref,
                                abs_delta_rmse=val,
                            )
                        )
    return hashes, checks


def strength_values(r):
    """Decode solver and conditioning strengths for the active analysis section."""
    w = r["penalty"]
    a = None if w == "direct" else 0 if w == "scalar" else 0.9
    b = {"uniform": 0, "positive": 0.9}.get(r["conditioning"])
    if r["section"] == "strength":
        if r["control"].startswith("w"):
            a = float(r["control"].split("-")[0][1:])
        b = float(r["control"].split("c")[-1])
    return a, b


def score_one(plan, e, art, section, rec, deploy, cache, evs, prev, bundle, refs):
    """Score one prediction section while keeping oracle and deployable results distinct."""
    oracle = section == "oracle"
    est = plan["estimators"]
    case = e["case"]
    result = defaultdict(list)
    hashes, checks = independent_checks(cache, rec, evs, plan, case, prev, oracle)
    result["e02-parity"] = checks
    if not oracle:
        result.update(diagnostics(cache, rec, evs, case, est))
        result.update(subgroups(cache, rec, evs, case, est))
        for k, v in deploy["conditioning"].items():
            model, c = k.split("/")
            result["packing"].append(
                dict(
                    case=case,
                    model=model,
                    conditioning=c,
                    sigma_255=20 if model == "frozen" else None if model == "oidn" else 15,
                    **v,
                )
            )
        for ref, ev in evs.items():
            m, _, *unused = ev.measure(bundle["beauty"], False)
            result["raw"].append(dict(**identities(e), reference=ref, **m, **ev.counts))
        c = rec["checks"]
        result["validity"].append(
            dict(
                case=case,
                **{k: v for k, v in c.items() if k != "tau"},
                **{"tau_" + k: v for k, v in c["tau"].items()},
            )
        )
    for tid, trace in rec["traces"].items():
        for row in trace:
            result["traces"].append(dict(case=case, trajectory=tid, **row))
    compact = {}
    direct_checks, metric_checks, zero_denoms = 0, 0, 0
    identity = identities(e)
    for r in rec["rows"]:
        sec = r["section"]
        if oracle and not r["uses_reference"]:
            # Join already verified deployable controls in the caller.
            continue
        if not oracle:
            assert not r["uses_reference"] and not r["map_reference"]
        if r["step"] > 1:
            trace = rec["traces"][r["tid"]]
            direct = deploy["conditioning"][r["group"]]
            assert (
                trace[0]["x_change_rms"] == 0
                and trace[0]["denoiser_seconds"] == direct["denoiser_seconds"]
            )
            assert r["direct"] == direct["direct"] and len(trace) >= r["step"]
            direct_checks += 1
        else:
            assert r["direct"] == r["pid"]
        asset = plan["assets"][r["model"]]
        sid = r["setting"]
        model, k, rho, sigma = est["settings"][sid]
        aux = 2 if r["score"] == "split-advantage" else 0
        a, b = strength_values(r)
        name = r["control"]
        case_key = dict(**identity, section=sec, setting=sid, control=name)
        ts = deploy["conditioning"][r["group"]]
        cost = price(deploy, r)
        calls = r["step"] + aux
        tag = dict(
            **case_key,
            model=model,
            k=k,
            rho=rho,
            sigma_255=sigma,
            conditioning=r["conditioning"],
            alpha_w=a,
            alpha_c=b,
            step=r["step"],
            calls=calls,
            solver=r["penalty"],
            score=r["score"],
            status="ok",
            uses_reference=r["uses_reference"],
            map_reference=r["map_reference"],
            prediction_id=r["pid"],
            weight_id=r["wid"],
            trajectory=r.get("tid"),
            direct_id=r["direct"],
        )
        source = art / section / case / "arrays.npz"
        source_meta = dict(
            run=plan["run_id"],
            dataset_sha256=plan["dataset_sha256"],
            checkpoint_sha256=asset["sha256"],
            training_seed=asset.get("training_seed"),
            stage=rec["metadata"]["stage"],
            prediction_path=source.as_posix(),
            prediction_sha256=rec["arrays_sha256"],
        )
        result["timing"].append(
            dict(
                **tag,
                auxiliary_calls=aux,
                score_seconds=r["map_seconds"],
                weight_seconds=r["weight_seconds"],
                setup_seconds=ts["setup"],
                c_seconds=ts["construction"],
                denoiser_seconds=r["denoiser_seconds"],
                solver_seconds=r["solver_seconds"],
                total_seconds=cost,
            )
        )
        if oracle:
            wid = r["wid"]
            weight = cache[wid]
            score = cache[rec["aliases"][f"{model}/{r['map_reference']}/score-{r['score']}"]]
            result["weights"].append(
                dict(
                    **case_key,
                    map_reference=r["map_reference"],
                    uses_reference=True,
                    **description(weight, "weight_"),
                    **description(score, "score_"),
                    below_rho=float((weight < rho).mean()),
                )
            )
        img = cache[r["pid"]]
        for ref, ev in evs.items():
            if oracle and ref != {"A": "B", "B": "A"}[r["map_reference"]]:
                continue
            ck = r["pid"], ref
            if ck not in compact:
                metrics, extras, *_ = ev.measure(img, not oracle and sec == "estimators")
                compact[ck] = metrics, extras
                zero_denoms += int(metrics["q"] is None)
            metrics, extras = compact[ck]
            if sec == "estimators" and not extras:
                _, extras, *_ = ev.measure(img, True)
                compact[ck] = metrics, extras
            if e["repeat"] == 1 and (e["spp"] == 8 or oracle):
                fresh = ev.metric.measure(img)
                assert all(abs(metrics[k0] - v) < 1e-14 for k0, v in fresh.items())
                metric_checks += 1
            point = dict(
                **tag,
                reference=ref,
                **metrics,
                **source_meta,
                solver_seconds=r["solver_seconds"],
                total_seconds=cost,
                zero_raw_error=metrics["q"] is None,
            )
            result["per-case"].append(point)
            if sec == "estimators":
                result["regions"].append(
                    {
                        **ev.counts,
                        **metrics,
                        **extras,
                        "case": case,
                        "setting": sid,
                        "control": name,
                        "reference": ref,
                    }
                )
    summary = dict(
        verified_arrays=hashes,
        historical=len(checks),
        direct_checks=direct_checks,
        independent_metrics=metric_checks,
        zero_denoms=zero_denoms,
        unique_scores=len(compact),
        main_calls=rec["actual_calls"],
        auxiliary_calls=rec.get("auxiliary_calls", 0),
        parity_calls=sum(p["calls"] for p in rec.get("parity", [])),
        bytes=rec["bytes"],
        unique_trajectories=len(rec["traces"]),
    )
    return result, summary


def link_controls(results, rec, case):
    """Connect each estimator result to its matched control within the case."""
    wanted = {
        (r["setting"], r["control"], r["map_reference"])
        for r in rec["rows"]
        if not r["uses_reference"]
    }
    for name in ("per-case", "timing"):
        for row in results["estimators"][name]:
            if row["section"] != "estimators":
                continue
            for source, target in (("A", "B"), ("B", "A")):
                if (row["setting"], row["control"], source) in wanted and (
                    name == "timing" or row["reference"] == target
                ):
                    results["oracle"][name].append(
                        {**row, "section": "oracle", "map_reference": source}
                    )


def score(art, rep, plan, e, prev, metadata, folder):
    """Verify the case, score its outputs and publish a resumable receipt."""
    before = perf_counter()
    case, split = e["case"], e["split"]
    oracle = split == "legacy"
    chosen = (
        lock_check(rep, metadata["run"], sha256(rep / "estimators/manifest.json"))
        if oracle
        else None
    )
    schedule = sha256(rep / "legacy-plan.json") if oracle else metadata["run"]
    with np.load(e["input_path"]) as src:
        bundle = dict(src)
    require_hash(Path(e["input_path"]), e["input_sha256"])
    refs = references(e)
    edges = shadows(bundle, refs)
    fixed = plan["settings"]["ffdnet"]["fixed"]
    results, checks = {}, {}
    expected = sorted(design(plan, split, chosen))
    actual = []
    shared = []
    for section in metadata["receipts"]:
        src = art / section / case
        rec = read_case(src)
        assert (
            rec["metadata"]["run_sha256"] == metadata["run"]
            and rec["metadata"]["schedule_sha256"] == schedule
        )
        actual.extend(key(r) for r in rec["rows"])
        # Shared trajectories put their non-reference comparator aliases beside
        # the low-spp predictions. Verify them and join only in the oracle table.
        if section == "estimators":
            shared = [r for r in rec["rows"] if r["section"] == "oracle"]
            assert len(shared) == (180 if oracle else 0)
            bases = {
                (r["setting"], r["control"]): r for r in rec["rows"] if r["section"] == "estimators"
            }
            for r in shared:
                assert not r["uses_reference"] and r["map_reference"] in ("A", "B")
                base = bases[r["setting"], r["control"]]
                assert all(
                    r[k] == base[k] for k in ("pid", "wid", "step", "direct", "tid", "conditioning")
                )
            rec["rows"] = [r for r in rec["rows"] if r["section"] != "oracle"]
        else:
            rec["rows"].extend(shared)
        with Cache(src / "arrays.npz") as cache:
            if section == "estimators":
                deploy = rec
                zero = cache[rec["aliases"]["aux/zero"]]
                evs = {k: Scoring(t, bundle, fixed, edges[k], zero) for k, t in refs.items()}
            results[section], checks[section] = score_one(
                plan, e, art, section, rec, deploy, cache, evs, prev, bundle, refs
            )
            if section == "oracle":
                link_controls(results, rec, case)
    assert sorted(actual) == expected
    keys = [
        (p["section"], p["setting"], p["control"], p["reference"])
        for r in results.values()
        for p in r["per-case"]
    ]
    assert len(keys) == len(set(keys)) and sum(s == "estimators" for s, *_ in keys) == 1188
    assert sum(s == "oracle" for s, *_ in keys) == (522 if oracle else 0)
    hashes = {}
    for section, tables in results.items():
        for name, rows in tables.items():
            if not rows:
                continue
            rel = f"{section}/{name}.csv"
            write_table(folder / rel, rows)
            hashes[rel] = sha256(folder / rel)
    write_json(folder / "receipt.json", dict(metadata=metadata, hashes=hashes, checks=checks))
    print(case, len(keys), "scores", round(perf_counter() - before, 1), "s", flush=True)


def fingerprint():
    """Identify scoring dependencies so changed code invalidates cached results."""
    return {
        name: sha256(source_file(name))
        for name in ("e03_score.py", "e03_lock.py", "e03_metrics.py", "e03_pilot.py")
    }


def main():
    """Process observations whose required prediction receipts are available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    art, rep = paths(args.run_id)
    plan = read_json(rep / "run.json")
    prev = archive(plan)
    sha = sha256(rep / "run.json")
    sources = fingerprint()
    pending = {e["case"]: e for e in plan["cases"]}
    while pending:
        for case, e in list(pending.items()):
            parts = ["estimators", "oracle"] if e["split"] == "legacy" else ["estimators"]
            if any(not (art / s / case / "receipt.json").exists() for s in parts):
                continue
            meta = dict(
                run=sha,
                sources=sources,
                scipy=scipy.__version__,
                receipts={s: sha256(art / s / case / "receipt.json") for s in parts},
            )
            folder = art / "scores-v2" / case
            if (folder / "receipt.json").exists():
                old = read_json(folder / "receipt.json")
                assert old["metadata"] == meta
                for rel, h in old["hashes"].items():
                    require_hash(folder / rel, h)
            else:
                score(art, rep, plan, e, prev, meta, folder)
            # Where both scorer versions exist, require identical
            # exported content before declaring the case complete.
            if e["split"] == "development" and (art / "scores" / case / "receipt.json").exists():
                assert (
                    read_json(art / "scores" / case / "receipt.json")["hashes"]
                    == read_json(folder / "receipt.json")["hashes"]
                )
            del pending[case]
        if not args.follow or not pending:
            break
        sleep(10)
    print("Remaining", len(pending))


if __name__ == "__main__":
    main()
