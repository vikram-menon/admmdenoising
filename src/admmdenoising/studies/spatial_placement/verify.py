"""E12 offline verifier. Stream only atomically completed jobs, with no inference."""

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from admmdenoising.core.weights import LUMA, _scaled_score, penalty_map
from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    canonical,
    check,
    digest,
    immutable,
    now,
    read_json,
    read_rows,
    sha256,
    verify,
    write_json,
)
from admmdenoising.studies.intermediate_training.scores import score
from admmdenoising.studies.intermediate_training.tables import table

from .cpu import check_cache, get_reader, keys, paths, read_job, trace_check
from .design import (
    BLOCKS,
    CFG,
    DEV,
    GROUPS,
    HIST,
    ID,
    OUT,
    REFS,
    ROLES,
    SEEDS,
    TEST,
    WORK,
    checked_run,
    gate,
    guarded,
    hashes,
    verify_files,
)
from .maps import Observation, condition, flat_score, image_weights


def save(path, rows):
    """Write a verified score table to its absolute destination."""
    check(path.resolve().is_relative_to(OUT.resolve()), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return table(str(path.resolve()), rows)


def independent(images, y, refs, rows):
    """Alternative per-pixel reduction for every image, threshold and target."""
    discrepancy = Counter()
    raw = y.astype(float)
    for ref, t in refs.items():
        l = np.sum(t * LUMA, axis=-1)
        tau = np.maximum(0.02, 0.5 * l)
        before = np.einsum("...c,c->...", raw - t, LUMA)
        dim = l <= np.percentile(l, 25)
        hi = l >= np.percentile(l, 99)
        eligible = hi & (np.abs(before) <= tau)
        den = np.sqrt(np.sum((raw - t) ** 2) / t.size)
        for key, z in images.items():
            row = rows[key, ref]
            diff = z.astype(float) - t
            e = np.sqrt(np.sum(diff**2) / diff.size)
            v = np.einsum("...c,c->...", diff, LUMA)
            for name, expect in dict(
                rgb_rmse=e,
                q=e / den,
                raw_rgb_rmse=den,
                luminance_bias=v.sum() / v.size,
                dim_rmse=np.sqrt(np.mean(v[dim] ** 2)),
                dim_bias=v[dim].mean(),
                highlight_rmse=np.sqrt(np.mean(v[hi] ** 2)),
                highlight_mae=np.abs(v[hi]).mean(),
            ).items():
                err = float(abs(row[name] - expect))
                check(err <= 1e-9, (key, name, err))
                discrepancy[name] = max(discrepancy[name], err)
            check(
                row["dim_n"] == dim.sum()
                and row["highlight_n"] == hi.sum()
                and row["eligible_highlights"] == eligible.sum()
                and row["lost_highlights"] == (eligible & (v < -tau)).sum(),
                "Masks or loss",
            )
            for sign, s in (("pos", 1), ("neg", -1)):
                out = v * s > tau
                prev = before * s > tau
                check(
                    row["output_" + sign] == out.sum()
                    and row["persistent_" + sign] == (prev & out).sum()
                    and row["new_" + sign] == (~prev & out).sum()
                    and row["raw_" + sign] == prev.sum()
                    and row["eligible_new_" + sign] == (~prev).sum(),
                    (key, sign),
                )
                excess = (np.abs(v) - tau)[out].sum()
                err = float(abs(excess - row["excess_" + sign]))
                discrepancy["excess"] = max(err, discrepancy["excess"])
                check(err <= 1e-9, (key, sign, err))
    return discrepancy


def check_job(reader, run, e, block, pin):
    """Rebuild a case's maps, validate conditioning and rescore its predictions."""
    split = e["split"]
    signed, record, images, maps = read_job(split, block, e, pin)
    bundle = reader.load(e)
    obs = Observation(bundle, BLOCKS[block])
    raw = digest(obs.y)
    y = obs.y
    perturb = e["parent"] == reader.cases[0]["parent"] and e["repeat"] == 1 and block != "A"
    if perturb:
        # Verify the operative interface using changed, unused stacks and guides.
        changed = dict(
            bundle,
            samples=np.zeros_like(bundle["samples"]),
            **{k: np.ones_like(bundle[k]) for k in ("normal", "depth", "albedo")},
        )
        alternate = Observation(changed, BLOCKS[block])
        flat = penalty_map(_scaled_score(flat_score(bundle["samples"])), 0.5, 0.9)
        check(np.array_equal(obs.fixed["flat"][0], flat), "Flat independent of guides")
    n_hist = 0
    for s in SEEDS:
        old = reader.cached(e, s)
        for g in GROUPS:
            model = run["models"][f"mixed-{s}-{g}"]
            _, ch = condition(obs.m, g)
            direct, dm = check_cache(old, g, "O", ch, raw, model)
            names = BLOCKS[block][g]
            weights = {k: (w, info) for k, w, info in obs.weights(names, direct)}
            if perturb and g == "uniform":
                other = image_weights(changed["beauty"], direct, only_r=block == "C")
                check(condition(alternate.m, g)[1] == ch, "Uniform C")
                for k, w, _ in alternate.weights(names, direct):
                    if k in other:
                        check(
                            np.array_equal(other[k], w) and np.array_equal(w, weights[k][0]),
                            "RGB only",
                        )
            for k in names:
                key = f"{s}_{g}_{k}"
                m = record["items"][key]
                check(
                    m["c_sha256"] == ch
                    and m["input_digest"] == raw
                    and m["model_sha256"] == model["model_sha256"]
                    and m["direct_sha256"] == digest(direct)
                    and m["first_trace_sha256"] == canonical(dm["trace"][0])
                    and m["trace_sha256"] == canonical(m["trace"]),
                    key,
                )
                trace_check(m["trace"], 1 if k == "O" else 8)
                w, info = weights.get(k, (None, None))
                if w is not None:
                    check(
                        np.array_equal(w, maps[key])
                        and digest(w) == m["w_sha256"]
                        and all(
                            m["map_info"][field] == v
                            for field, v in info.items()
                            if not field.endswith("_s")
                        ),
                        key,
                    )
                    if k in HIST:
                        check(
                            np.sort(maps[key], axis=None).tobytes()
                            == np.sort(obs.p, axis=None).tobytes(),
                            key,
                        )
                        n_hist += 1
                if m["source"] == ID:
                    check(
                        (g, k) not in old
                        and m["array"] == key
                        and m["archive_sha256"] == record["linear_sha256"]
                        and Path(m["prediction"]) == paths(split, block, e) / "linear.npz",
                        key,
                    )
                else:
                    images[key], cache = check_cache(old, g, k, ch, raw, model, w)
                    check(all(m[f] == v for f, v in cache.items()), key)
                check(digest(images[key]) == m["prediction_sha256"], key)
    refs = reader.targets(e)
    check({k: digest(v) for k, v in refs.items()} == record["targets"], "Target identities")
    saved = {(r["key"], r["reference"]): r for r in record["scores"]}
    new, _ = score(images, y, refs)
    check(
        len(new) == len(saved) and all(saved[r["key"], r["reference"]] == r for r in new),
        "Re-score from disk",
    )
    if split == DEV and block == "A":
        for (key, ref), r in saved.items():
            s, g, k = key.split("_")
            if record["items"][key]["source"] == ID:
                continue
            prev = reader.ledger[e["case"], int(s), g, k][ref]
            for field, val in r.items():
                if field in ("key", "reference") or val is None or isinstance(val, bool):
                    continue
                check(abs(float(prev[field]) - val) <= 1e-9, (key, ref, field))
    errors = independent(images, y, refs, saved)
    return dict(
        receipt=sha256(paths(split, block, e) / "receipt.json"),
        independent_max=dict(errors),
        scores=len(saved),
        new=signed["new"],
        reused=signed["reused"],
        histograms=n_hist,
        map_count=len(maps),
        perturbation=perturb,
    )


def stream(split, reader, run, pin, wait):
    """Verify case receipts as the designated development or transfer blocks finish."""
    blocks = ["A", "B"] if split == DEV else ["C"]
    start = time.perf_counter()
    verified = {}
    for block in blocks:
        pending = {e["case"]: e for e in reader.cases}
        while pending:
            available = [
                e for e in pending.values() if (paths(split, block, e) / "receipt.json").is_file()
            ]
            if not available:
                check(wait, ("Missing", block, list(pending)))
                time.sleep(6)
                continue
            for e in available:
                value = check_job(reader, run, e, block, pin)
                verified[block + "/" + e["case"]] = value
                pending.pop(e["case"])
                n = len(reader.cases) - len(pending)
                if n % 6 == 0 or n == 1:
                    print(
                        now(),
                        block,
                        n,
                        "cases verified",
                        sum(r["scores"] for r in verified.values()),
                        flush=True,
                    )
        p = OUT / split / (block + "-block.json")
        while wait and not p.exists():
            time.sleep(2)
        receipts = read_json(p)["receipts"]
        check(
            receipts
            == {e["case"]: verified[block + "/" + e["case"]]["receipt"] for e in reader.cases},
            "Block mismatch",
        )
    info = {
        k: sum(v[k] for v in verified.values())
        for k in ("scores", "new", "reused", "histograms", "map_count", "perturbation")
    }
    info["independent_max"] = {
        k: max(v["independent_max"][k] for v in verified.values())
        for k in next(iter(verified.values()))["independent_max"]
    }
    info["receipts"] = {k: v["receipt"] for k, v in verified.items()}
    info["pin"] = pin
    info["blocks"] = hashes([OUT / split / (block + "-block.json") for block in blocks])
    info["source"] = sha256(source_file("e12_verify.py"))
    p = OUT / split / "rescore.json"
    if not p.exists():
        immutable(
            p,
            dict(
                verified=info,
                command=sys.orig_argv,
                utc=now(),
                elapsed_with_wait_s=time.perf_counter() - start,
            ),
        )
    check(read_json(p)["verified"] == info, "Offline verification changed")
    return info


def records(split, reader, run, pin, info):
    """Collect predictions, traces, map histograms and reuse evidence into linked tables."""
    out = OUT / split
    maps, traces, ledgers, reuse = [], [], [], []
    sizes, steps = Counter(), Counter()
    seen = set()
    shared = {}
    blocks = ["A", "B"] if split == DEV else ["C"]
    for e in reader.cases:
        for block in blocks:
            d = paths(split, block, e)
            receipt = verify(d / "receipt.json", info["receipts"][block + "/" + e["case"]])
            signed, rec, _, _ = read_job(split, block, e, pin, arrays=False)
            scores = {(r["key"], r["reference"]): r for r in rec["scores"]}
            for key in keys(block):
                s, g, k = key.split("_")
                m = rec["items"][key]
                direct = k == "O"
                trained = run["models"][f"mixed-{s}-{g}"]
                cached = m["source"] != ID
                n = 1 if direct else 8
                variant = m["map_info"] or {}
                arm = g + "/" + k
                common = dict(
                    case=e["case"],
                    parent=e["parent"],
                    family=e["family"],
                    spp=e["spp"],
                    repeat=e["repeat"],
                    split=split,
                    render_seed=e["first_seed"],
                    training_seed=int(s),
                    block=block,
                    conditioning=g,
                    arm=k,
                    method=arm,
                )
                identity = dict(
                    source=m["source"],
                    prediction=m["prediction"],
                    array=m["array"],
                    archive_sha256=m["archive_sha256"],
                    prediction_sha256=m["prediction_sha256"],
                    source_receipt_sha256=m.get("receipt_sha256", receipt),
                    e12_receipt_sha256=receipt,
                    trace_sha256=m["trace_sha256"],
                    input_digest=m["input_digest"],
                    first_source=m["first_source"],
                    direct_sha256=m["direct_sha256"],
                    first_trace_sha256=m["first_trace_sha256"],
                    model=trained["id"],
                    model_sha256=m["model_sha256"],
                    checkpoint_sha256=trained["checkpoint_sha256"],
                    c_sha256=m["c_sha256"],
                    w_sha256=m["w_sha256"],
                )
                if cached:
                    reuse.append(
                        dict(
                            **common,
                            **identity,
                            step=n,
                            rho=None if direct else 0.5,
                            target_mean=rec["targets"]["mean"],
                            target_A=rec["targets"]["A"],
                            target_B=rec["targets"]["B"],
                        )
                    )
                sizes[arm] += 1
                steps["reused" if cached else "new"] += n
                # Group by input, conditioning and training seed. Only the penalty assignment may
                # vary between matched predictions.
                group = e["case"], g, s
                first = (
                    m["input_digest"],
                    m["direct_sha256"],
                    m["first_trace_sha256"],
                    m["c_sha256"],
                    m["model_sha256"],
                )
                check(shared.setdefault(group, first) == first, "Within-fit pair identity")
                if not direct:
                    info_row = dict(
                        {**common, **variant},
                        shared_map_s=rec["shared_map_s"],
                        maps=(d / "maps.npz").as_posix(),
                        archive_sha256=rec["maps_sha256"],
                        array=key,
                        rgb_scores_shared_s=variant.get("rgb_scores_shared_s"),
                    )
                    maps.append(info_row)
                for step in m["trace"]:
                    row = dict(
                        **common, trace_sha256=m["trace_sha256"], cached=cached or step["step"] == 1
                    )
                    for field in (
                        "step",
                        "primal_rms",
                        "dual_rms",
                        "x_change_rms",
                        "z_change_rms",
                        "u_change_rms",
                        "negative",
                        "above_white",
                        "clipped",
                        "denoiser_seconds",
                        "solver_seconds",
                    ):
                        row[field] = step.get(field)
                    traces.append(row)
                for ref in REFS:
                    unique = e["case"], g, s, k, ref
                    check(unique not in seen, unique)
                    seen.add(unique)
                    row = dict(
                        **common,
                        **identity,
                        run=ID,
                        status="ok",
                        cached=cached,
                        solver={"O": "single", "S": "scalar", "F": "firefly", "P": "pooled"}.get(
                            k, k
                        ),
                        step=n,
                        rho=None if direct else 0.5,
                        sigma_255=15,
                        alpha_C=CFG["alpha_C"][g],
                        alpha_W=0 if k in ("O", "S") else 0.9,
                        variant=k,
                        replicate=variant.get("replicate"),
                        dy=variant.get("dy"),
                        dx=variant.get("dx"),
                        last_seed=e["last_seed"],
                        input_sha256=e["input_sha256"],
                        manifest_sha256=e["manifest_sha256"],
                        ref_a_sha256=e["ref_a_sha256"],
                        ref_b_sha256=e["ref_b_sha256"],
                        target_sha256=rec["targets"][ref],
                        logical_solver_s=m["trace"][-1]["solver_seconds"],
                        job_s=signed["elapsed_s"],
                        job_score_s=signed["score_s"],
                        w_build_s=variant.get("w_build_s"),
                        new_calls=0 if cached else 7,
                        **scores[key, ref],
                    )
                    ledgers.append(row)
    expected = CFG["expected"][split]
    check(
        sizes == {g + "/" + k: expected["pairs"] for g in GROUPS for k in ROLES[split][g]},
        "Cardinality",
    )
    extra = info["new"] - expected["new"]
    check(
        0 <= extra <= (360 if split == TEST else 0)
        and info["reused"] == len(reuse) == expected["reused"] - extra
        and steps["new"] == expected["new_steps"] + extra * 8
        and len(traces) == sum(steps.values())
        and len(ledgers) == len(seen) == expected["scores"] == info["scores"]
        and len(maps) == info["map_count"]
        and info["histograms"] == (2880 if split == DEV else 720)
        and info["perturbation"] == 2
        and len(shared) == expected["pairs"] * 2,
        "Coverage mismatch",
    )
    names = (
        "per-case.csv.gz",
        "traces.csv.gz",
        "maps.csv.gz",
        "histogram-checks.csv.gz",
        "reuse.csv",
    )
    hist = [r for r in maps if r["histogram_required"]]
    check(len(hist) == info["histograms"] and all(r["histogram_equal"] for r in hist), "Histograms")
    for name, rows in zip(names, (ledgers, traces, maps, hist, reuse), strict=True):
        save(out / name, rows)
    coverage = dict(
        split=split,
        observations=len(reader.cases),
        parents=len({e["parent"] for e in reader.cases}),
        predictions=sum(sizes.values()),
        reused=len(reuse),
        new=info["new"],
        scores=len(ledgers),
        reused_by_source=dict(Counter(r["source"] for r in reuse)),
        by_method=dict(sizes),
        new_calls=steps["new"] // 8 * 7,
        new_steps=steps["new"],
        all_trace_rows=len(traces),
        unique_scores=len(seen),
        maps=len(maps),
        histograms_checked=len(hist),
        invariant_histograms=sum(r["invariant"] for r in hist),
        constant_maps=sum(r["constant"] for r in maps),
        tied_scores=sum(bool(r["all_tied"]) for r in maps),
        missing=[],
        duplicate_keys=0,
        files=hashes([out / n for n in names]),
        independent_rescores=info["scores"],
    )
    immutable(out / "coverage.json", coverage)
    print(coverage, flush=True)


def main():
    """Select the authorized split and run the requested verification stage."""
    action, split = sys.argv[1:]
    check(split in ROLES and action in ("stream", "offline"), "Expected stream/offline and split")
    cv2.setNumThreads(1)
    run = checked_run()
    pin = gate() if split == TEST else sha256(OUT / "run.json")
    if split == DEV:
        from .dev import audit_sources

        check(
            audit_sources() == (run["entries"], run["models"], run["provenance"]),
            "Development sources",
        )
    reader = get_reader(split, run)
    info = stream(split, reader, run, pin, action == "stream")
    records(split, reader, run, pin, info)


if __name__ == "__main__":
    guarded(main)
