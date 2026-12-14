"""Verify archives, rescore all pixels and independently check representative cases."""

import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.bright_dark_errors.replay import check_prediction, encode, error
from admmdenoising.studies.pooled_variance.maps import Maps

from .data import check, digest, immutable, load, read_json, read_rows, sha256, targets, verify
from .models import ARMS, PAIRS, identity
from .scores import score
from .sweep_cpu import directory, read_job, stage
from .sweep_design import CENTERS, ID, OUT, PLAN, REFS, SEEDS, SOLVERS, WORK, clock, original
from .sweep_preflight import settings
from .tables import table


def save(path, rows):
    """Write the supplied records under the supplementary export path."""
    path = path.resolve()
    check(any(path.is_relative_to(p.resolve()) for p in (WORK, OUT)), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return table(str(path), rows)


def controls():
    """Index the original one-call scores used to check the sweep."""
    file = original("artifact-metrics.csv.gz")
    rows = list(read_rows(file))
    check(
        len(rows) == 6480 and all(r["split"] == "dev-v2" and r["status"] == "ok" for r in rows),
        file,
    )
    save(OUT / "controls.csv.gz", rows)
    return {
        (r["case"], r["distribution"], int(r["training_seed"]), r["conditioning"]): r
        for r in rows
        if r["solver"] == "single" and r["reference"] == "mean"
    }


def independent(images, raw, refs, rows, errors):
    """Recalculate errors directly from pixels and track discrepancies by metric."""
    raw = raw.astype(float)
    for name, t in refs.items():
        y = np.sum(t * LUMA, axis=-1)
        tau = np.maximum(0.02, 0.5 * y)
        raw_error = error(raw, t)
        before = [raw_error < -tau, abs(raw_error) <= tau, raw_error > tau]
        dim, high = y <= np.percentile(y, 25), y >= np.percentile(y, 99)
        raw_rgb = np.sqrt(np.sum((raw - t) ** 2) / t.size)
        display = encode(t)
        for row in rows:
            if row["reference"] != name:
                continue
            x = images[row["key"]].astype(float)
            check_prediction(
                t,
                y,
                tau,
                dim,
                high,
                raw_rgb,
                before,
                display,
                x,
                dict(transitions=row, regions=row, display=row),
                errors,
            )
            lum = error(x, t)
            for field, expected in (
                ("luminance_bias", lum.sum() / lum.size),
                ("luminance_rmse", np.sqrt((lum**2).sum() / lum.size)),
            ):
                errors[field] = max(errors[field], abs(float(expected) - row[field]))
                check(errors[field] < 1e-12, field)


def save_block(label, lock, dev, old):
    """Reopen a completed penalty block and publish rescored cases and traces."""
    cpu = time.process_time()
    start = time.perf_counter()
    block_path = OUT / (label + "-block.json")
    block = read_json(block_path)
    shuffled = label == "shuffle"
    rho = block["rho"]
    check(
        block["plan"] == lock
        and block["shuffled"] == shuffled
        and rho in CENTERS
        and (shuffled or str(rho) == label),
        label,
    )
    dest = OUT / label
    stats = dest / "checks.json"
    if stats.exists():
        val = read_json(stats)
        verify(block_path, val["block"])
        for f, h in val["tables"].items():
            verify(dest / f, h)
        return
    models = read_json(OUT / "run.json")["models"]
    taglist = PAIRS[3:] if shuffled else PAIRS
    check(set(block["receipts"]) == {e["case"] + "/" + t for e in dev for t in taglist}, label)
    rows, traces, fingerprints, errors = [], [], {}, Counter()
    alt = 0
    scalar_movement = []
    for i, e in enumerate(dev):
        case = e["case"]
        bundle = load(e, "dev-v2")
        refs = targets(e, "dev-v2")
        m = Maps(bundle, need_pool=not shuffled)
        raw = bundle["beauty"]
        w = {}
        if shuffled:
            donor = m.weight("firefly", rho, 0.9)
            for s in PLAN["shuffle_seeds"]:
                x = m.weight("fire-shuffled", rho, 0.9, s)
                check(np.array_equal(np.sort(x, axis=None), np.sort(donor, axis=None)), case)
                w["fire-shuffled", s] = x
            check(len({digest(x) for x in w.values()} | {digest(donor)}) == 6, case)
        else:
            w = {(s, None): m.weight(s, rho, 0.0 if s == "scalar" else 0.9) for s in SOLVERS}
        ch = {
            a: digest(
                np.full((256, 256), 15 / 255, dtype="f")
                if a == "uniform"
                else m.conditioning(a, 15)[0]
            )
            for a in ARMS
        }
        # The spatial digest detects movement. The sorted digest should stay unchanged when a
        # control merely permutes the same weights.
        h = {k: (digest(v), digest(np.sort(v, axis=None))) for k, v in w.items()}
        for tag in taglist:
            d = directory(e, tag, rho, shuffled)
            verify(d / "receipt.json", block["receipts"][case + "/" + tag])
            receipt, rec, pix = read_job(e, tag, rho, shuffled, lock)
            dist, seed = identity(tag)
            check(rec["target_sha256"] == {r: digest(y) for r, y in refs.items()}, case)
            rescored, _ = score(pix, raw, refs)
            saved = {(r["key"], r["reference"]): r for r in rec["scores"]}
            check(all(r == saved[r["key"], r["reference"]] for r in rescored), "Score mismatch")
            # One scene at each spp, covering all checkpoints, settings and shuffles.
            if i in (0, 27):
                independent(pix, raw, refs, rec["scores"], errors)
                alt += len(rec["scores"])
            for k, md in rec["meta"].items():
                a = md["conditioning"]
                model = models[tag + "-" + a]
                direct = old[case, dist, seed, a]
                spec = md["solver"], md["shuffle_seed"]
                check(
                    k == a + "-" + spec[0] + ("-" + str(spec[1]) if shuffled else "")
                    and rec["checkpoint"] == model["checkpoint_sha256"] == direct["checkpoint"]
                    and model["model_sha256"] == direct["model_sha256"]
                    and md["direct_sha256"] == direct["prediction_sha256"]
                    and ch[a] == md["c_sha256"] == direct["c_sha256"]
                    and digest(raw) == md["input_digest"] == direct["input_digest"]
                    and md["alpha_C"] == model["alpha_C"]
                    and md["alpha_W"] == (0 if spec[0] == "scalar" else 0.9)
                    and md["sigma_255"] == 15
                    and len(md["trace"]) == md["step"] == 8
                    and md["rho"] == rho
                    and md["w_min"] > 0
                    and abs(md["w_mean"] - rho) < 1e-6
                    and h[spec] == (md["w_sha256"], md["histogram_sha256"]),
                    (case, tag, k),
                )
                check(not shuffled or md["donor_sha256"] == digest(donor), case)
                check(
                    all(
                        np.isfinite(list(r.values())).all()
                        and 0 <= r["clipped"] <= 1
                        and r["step"] == j
                        for j, r in enumerate(md["trace"], 1)
                    ),
                    k,
                )
                if spec[0] == "scalar":
                    scalar_movement.append(md["direct_rms_difference"])
                key = (case, tag, k)
                check(key not in fingerprints, key)
                fingerprints[key] = md["prediction_sha256"]
                base = dict(
                    run=ID,
                    dataset="v2",
                    **e,
                    layout=e["parent"],
                    model=model["id"],
                    training_seed=seed,
                    distribution=dist,
                    checkpoint=rec["checkpoint"],
                    model_sha256=model["model_sha256"],
                    prediction=(d / "linear.npz").as_posix(),
                    array=k,
                    archive_sha256=rec["archive_sha256"],
                    job_score_s=receipt["score_s"],
                    status="ok",
                )
                base.update({name: v for name, v in md.items() if name != "trace"})
                for ref in REFS:
                    rows.append(
                        dict(**base, target_sha256=rec["target_sha256"][ref], **saved[k, ref])
                    )
                for tr in md["trace"]:
                    traces.append(dict(case=case, model=model["id"], array=k, rho=rho, **tr))
        if i % 10 == 0:
            print(label, i, len(rows), clock()["utc"], flush=True)
    expected = 900 if shuffled else 2160
    check(
        len(fingerprints) == expected
        and len(rows) == 3 * expected
        and len(traces) == expected * 8
        and alt == expected // 10,
        label,
    )
    if not shuffled:
        check(len(scalar_movement) == 720 and min(scalar_movement) > 0, label)
    hashes = {
        f: save(dest / f, seq) for f, seq in (("per-case.csv.gz", rows), ("traces.csv.gz", traces))
    }
    for name, data in (("per-case.csv.gz", rows), ("traces.csv.gz", traces)):
        for a, b in zip(data, read_rows(dest / name), strict=True):
            check(all(b[k] == (str(v) if v is not None else "") for k, v in a.items()), name)
    immutable(
        stats,
        dict(
            block=sha256(block_path),
            tables=hashes,
            stage=lock,
            predictions=expected,
            unique_keys=len(fingerprints),
            unique_pixels=len(set(fingerprints.values())),
            verified_reference_scores=len(rows),
            trace_steps=len(traces),
            separate_scorer_checks=alt,
            separate_max_discrepancy=dict(errors),
            scalar_rms_min=min(scalar_movement, default=None),
            elapsed=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            command=sys.orig_argv,
            source=sha256(Path(__file__)),
            **clock(),
        ),
    )
    print("Verified", label, expected, len(rows), alt, flush=True)


def main(args):
    """Export named blocks or follow newly completed work in streaming mode."""
    settings()
    lock, dev = stage()
    old = controls()
    check(len(old) == 720, "Historical direct calls")
    for label in args:
        if label == "stream":
            for rho in CENTERS:
                while not (OUT / (str(rho) + "-block.json")).exists():
                    check(clock()["before_reserve_s"] > 0, "No new blocks in reserve")
                    time.sleep(15)
                save_block(str(rho), lock, dev, old)
        else:
            check(label in [*map(str, CENTERS), "shuffle"], label)
            save_block(label, lock, dev, old)


if __name__ == "__main__":
    main(sys.argv[1:])
