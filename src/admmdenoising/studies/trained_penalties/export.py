"""E11 archival audit and lossless ledger export. Never runs a denoiser."""

import csv
import gzip
import io
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

import cv2
import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as old

from .run import directory, failure, maps, progress, restore, score
from .sources import (
    NEW,
    OLD,
    REFS,
    SEEDS,
    TEST,
    C,
    cases,
    check,
    checked,
    digest,
    history,
    key,
    ledger,
    load,
    models,
    now,
    originals,
    path,
    read,
    registry,
    rows,
    sha256,
    sources,
    write,
)


def equal(x, y):
    """Compare archived and exported field representations."""
    if x is None:
        return y in (None, "")
    if isinstance(x, (bool, int)):
        return str(x) == str(y)
    return y not in (None, "") and abs(float(x) - float(y)) <= 1e-9


def independent(y, z, t):
    """Separate moment, threshold and mask calculations on every saved image."""
    d = z.astype(np.float64) - t
    before = y.astype(np.float64) - t
    lum = np.einsum("ijk,k->ij", t, LUMA)
    tau = np.maximum(0.02, lum / 2)
    err, raw = d @ LUMA, before @ LUMA
    e = float(np.sqrt(np.sum(d**2) / d.size))
    den = float(np.sqrt(np.sum(before**2) / before.size))
    dim, high = lum <= np.percentile(lum, 25), lum >= np.percentile(lum, 99)
    eligible = high & (np.abs(raw) <= tau)
    out = dict(
        q=e / den if den else None,
        rgb_rmse=e,
        raw_rgb_rmse=den,
        luminance_bias=float(err.mean()),
        dim_n=int(dim.sum()),
        dim_rmse=float(np.sqrt(np.mean(err[dim] ** 2))),
        dim_bias=float(err[dim].mean()),
        highlight_n=int(high.sum()),
        highlight_rmse=float(np.sqrt(np.mean(err[high] ** 2))),
        highlight_mae=float(np.abs(err[high]).mean()),
        eligible_highlights=int(eligible.sum()),
        lost_highlights=int((eligible & (err < -tau)).sum()),
    )
    for sign, scale in (("pos", 1), ("neg", -1)):
        initial, final = scale * raw > tau, scale * err > tau
        excess = np.clip(scale * err - tau, 0, None)
        for k, mask in dict(
            raw=initial,
            output=final,
            new=final & ~initial,
            persistent=final & initial,
            eligible_new=~initial,
        ).items():
            out[f"{k}_{sign}"] = int(mask.sum())
        out["excess_" + sign] = float(excess.sum())
        out["new_excess_" + sign] = float(excess[~initial].sum())
    return out


def init(run):
    """Bind the verification worker to the recorded test case order."""
    global H, V, READER
    cv2.setNumThreads(1)
    H, V = load(run)
    READER = old.Reader(TEST)
    assert READER.cases == V["cases"]


def audit(i):
    """Reopen one case and assess the saved scores against the independent calculation."""
    e = V["cases"][i]
    rec, images = restore(V, H, e)
    b = READER.load(e)
    y = b["beauty"]
    c, w, info = maps(b)
    prior, meta = originals(V, e, b, c, w["F1"])
    refs = READER.targets(e)
    assert rec["targets"] == {k: digest(t) for k, t in refs.items()}
    d = directory(V, e)
    for k, z in images.items():
        m = V["methods"][k]
        arm = m["arm"]
        first = meta[key("O", m["training_seed"])]
        new = rec["predictions"][k]
        assert new["direct_sha256"] == first["prediction_sha256"]
        assert new["algorithm"] == m["solver"] and new["step"] == m["step"] == 8
        assert new["input_digest"] == digest(y) and new["c_sha256"] == first["c_sha256"] == digest(
            c
        )
        for name in ("w_sha256", "w_mean", "w_min", "w_max"):
            assert new[name] == info[arm][name]
        assert new["output_min"] == float(z.min()) and new["output_max"] == float(z.max())
        t1 = new["trace"][0]
        assert all(t1[f] == x for f, x in first["trace"][0].items() if f != "solver_seconds")
        assert (
            t1["x_change_rms"] == 0 and t1["primal_rms"] == t1["z_change_rms"] == t1["u_change_rms"]
        )
        meta[k] = dict(
            **m,
            **{a: b for a, b in new.items() if a not in m},
            prediction=(d / "linear.npz").as_posix(),
            array=k,
            archive_sha256=rec["archive_sha256"],
            receipt=(d / "receipt.json").as_posix(),
            receipt_sha256=sha256(d / "receipt.json"),
        )
    images.update(prior)
    assert set(images) == set(meta) == set(V["methods"])
    replay = score(images, y, refs)
    n, largest = 0, 0.0
    for ref, t in refs.items():
        for k, z in images.items():
            a, saved = replay[ref][k], rec["scores"][ref][k]
            assert set(a) == set(saved) and all(equal(x, saved[f]) for f, x in a.items()), (
                i,
                ref,
                k,
            )
            assert (
                sum(a[u + "_to_" + v] for u in ("neg", "ok", "pos") for v in ("neg", "ok", "pos"))
                == 65536
            )
            for sign in ("pos", "neg"):
                assert a["output_" + sign] == a["persistent_" + sign] + a["new_" + sign]
            for f, x in independent(y, z, t).items():
                assert equal(x, a[f]), (i, ref, k, f, x, a[f])
                if x is not None:
                    largest = max(largest, abs(x - a[f]))
                n += 1
    return meta, rec["scores"], rec["targets"], n, largest


def pilot_checks(v, h, prod):
    """Verify pilot replay evidence and its relationship to production work."""
    p = path(v["run"]) / "pilot.json"
    check(p, prod["pilot"])
    a = read(p)
    assert a["lock"] == h and a["indices"] == [0, 3] and a["redundant_calls"] == 159
    checks = []
    for i, r in zip(a["indices"], a["results"], strict=True):
        e = v["cases"][i]
        assert r["receipt"] == prod["receipts"][e["case"]]
        rec, _ = restore(v, h, e)
        assert r["replay"] == rec["parity"] and set(r["replay"]) == set(map(str, SEEDS))
        for s, b in r["replay"].items():
            for k in ("direct", "firefly_1", "cold_P"):
                checks.append(b[k])
                if k == "cold_P":
                    assert b[k]["expected"] == rec["predictions"][key("P", s)]["prediction_sha256"]
    checks.extend(a["fresh_process"]["checks"].values())
    assert len(checks) == 27 and all(d[k] <= t for d in checks for k, t in C["tolerance"].items())
    assert all(d["exact"] == (d["actual"] == d["expected"]) for d in checks)
    return dict(
        checks=len(checks),
        exact=sum(d["exact"] for d in checks),
        max_abs=max(d["rgb_max"] for d in checks),
        max_rms=max(d["rgb_rms"] for d in checks),
    )


def export_rows(v, e, meta, scores, targets, old_rows):
    """Flatten a case into linked prediction, reuse and iteration records."""
    per_case, reuse, traces = [], [], []
    for arm in C["expected_images"]:
        for s in SEEDS if C["expected_images"][arm] == 360 else [None]:
            k = key(arm, s)
            r = meta[k]
            assert all(r[f] == x for f, x in v["methods"][k].items())
            is_new = arm in NEW
            a = dict(
                run=v["run"],
                **e,
                **{f: x for f, x in r.items() if f != "trace"},
                origin="new" if is_new else "E10",
                K=r["step"],
                map_variant=r["solver"],
                alpha_W=r["alpha"],
                map_replicate=1,
                fresh_calls=7 if is_new else 0,
                cached_steps=1 if is_new else r["step"],
            )
            if is_new:
                for t in r["trace"]:
                    traces.append(
                        dict(
                            run=v["run"],
                            **e,
                            **v["methods"][k],
                            K=8,
                            step_origin=("E10/O" if t["step"] == 1 else "new"),
                            calls=int(t["step"] > 1),
                            c_sha256=r["c_sha256"],
                            w_sha256=r["w_sha256"],
                            alpha_W=r["alpha"],
                            prediction=a["prediction"],
                            array=k,
                            direct_sha256=r["direct_sha256"],
                            map_variant=r["solver"],
                            map_replicate=1,
                        )
                        | t
                    )
            else:
                reuse.append(
                    dict(
                        **a,
                        **{"target_" + ref: targets[ref] for ref in REFS},
                        **{"q_" + ref: scores[ref][k]["q"] for ref in REFS},
                    )
                )
            for ref in REFS:
                metrics = scores[ref][k]
                if not is_new:
                    previous = old_rows[k][ref]
                    assert previous["target_sha256"] == targets[ref]
                    assert previous["prediction_sha256"] == a["prediction_sha256"]
                    for f, x in metrics.items():
                        if f not in ("psnr_db", "ssim", "display_mse"):
                            assert equal(x, previous[f]), (e["case"], k, ref, f, x, previous[f])
                per_case.append(dict(**a, reference=ref, target_sha256=targets[ref], **metrics))
    return {"per-case.csv.gz": per_case, "reuse.csv": reuse, "traces.csv.gz": traces}


class Tables:
    """Atomic CSV export, or compare the same stream cell by cell on offline replay."""

    def __init__(self, out, verify):
        """Track the destination, open files and whether to compare or write rows."""
        self.out, self.verify = out, verify
        self.stack = ExitStack()
        self.files = {}
        self.counts = Counter()

    def add(self, name, data):
        """Stream records into a new table or check them against the published rows."""
        p = self.out / name
        if name not in self.files:
            fields = list(dict.fromkeys(k for r in data for k in r))
            if self.verify:
                self.files[name] = (fields, rows(p))
            else:
                f = self.stack.enter_context(p.with_suffix(p.suffix + ".tmp").open("wb"))
                if name.endswith(".gz"):
                    f = self.stack.enter_context(
                        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0)
                    )
                stream = self.stack.enter_context(io.TextIOWrapper(f, encoding="utf8", newline=""))
                w = csv.DictWriter(stream, fields, lineterminator="\n")
                w.writeheader()
                self.files[name] = (fields, w)
        fields, f = self.files[name]
        if self.verify:
            for r in data:
                row = next(f)
                assert set(r) <= row.keys() and all(
                    row[k] == ("" if r.get(k) is None else str(r[k])) for k in row
                ), (name, r)
        else:
            f.writerows(data)
        self.counts[name] += len(data)

    def finish(self):
        """Close the table streams and complete the export or comparison."""
        self.stack.close()
        for name, (_, f) in self.files.items():
            p = self.out / name
            if self.verify:
                # Reading exactly the expected rows would miss a stale suffix from a previous
                # export. Require end of file as well.
                assert next(f, None) is None
            else:
                p.with_suffix(p.suffix + ".tmp").replace(p)


def export(run, verify=False):
    """Audit case archives and assemble or verify the full evidence tables."""
    start = time.perf_counter()
    h, v = load(run)
    out = path(run)
    prod = read(out / "production.json")
    assert prod["lock"] == h and set(prod["receipts"]) == {e["case"] for e in v["cases"]}
    assert history() == v["provenance"] and cases() == v["cases"] and models() == v["models"]
    assert registry(v["models"]) == v["methods"]
    index = ledger(v["cases"], v["methods"])
    assert sources(v["cases"], v["methods"], index) == v["sources"]
    for e in v["cases"]:
        check(directory(v, e) / "receipt.json", prod["receipts"][e["case"]])
    smoke = pilot_checks(v, h, prod)
    tables = Tables(out, verify)
    unique, steps, counts, containers = set(), set(), Counter(), {"new": set(), "E10": set()}
    independent_values = zero = calls = 0
    largest = 0.0
    with ProcessPoolExecutor(2, initializer=init, initargs=(run,)) as pool:
        for i, (e, result) in enumerate(
            zip(v["cases"], pool.map(audit, range(120)), strict=True), 1
        ):
            meta, scores, targets, n, gap = result
            independent_values += n
            largest = max(largest, gap)
            bundle = export_rows(v, e, meta, scores, targets, index[e["case"]])
            for r in bundle["per-case.csv.gz"]:
                containers[r["origin"]].add(r["prediction"])
                logical = r["case"], r["arm"], r["training_seed"], r["reference"]
                assert logical not in unique
                unique.add(logical)
                counts[r["arm"]] += int(r["reference"] == "mean")
                zero += int(r["zero_denominator"])
            for r in bundle["traces.csv.gz"]:
                k = r["case"], r["arm"], r["training_seed"], r["step"]
                assert k not in steps
                steps.add(k)
                calls += r["calls"]
            for name, data in bundle.items():
                tables.add(name, data)
            if i % 10 == 0:
                print(
                    "Replay",
                    i,
                    "cases",
                    len(unique),
                    "scores",
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    tables.finish()
    assert counts == C["expected_images"] and tables.counts == {
        "per-case.csv.gz": 6480,
        "traces.csv.gz": 8640,
        "reuse.csv": 1080,
    }
    assert calls == 7560 and len(steps) == 8640 and len(unique) == 6480
    assert len(containers["new"]) == 120 and len(containers["E10"]) == 360
    reused = sum(counts[a] for a in OLD)
    result = dict(
        lock=h,
        production=sha256(out / "production.json"),
        pilot=smoke,
        files=tables.counts,
        inputs=len(index),
        references=len({e[k] for e in v["cases"] for k in ("ref_a_sha256", "ref_b_sha256")}),
        manifests=len({e["manifest_sha256"] for e in v["cases"]}),
        images_by_arm=counts,
        new=sum(counts[a] for a in NEW),
        reused=reused,
        archived_containers=len(containers["E10"]),
        new_containers=len(containers["new"]),
        step_rows=len(steps),
        new_calls=calls,
        cached_step_rows=len(steps) - calls,
        score_replays=len(unique),
        archived_score_matches=reused * len(REFS),
        zero_denominators=zero,
        independent_values=independent_values,
        independent_max_abs=largest,
        hashes=old.hashes([out / k for k in tables.files]),
    )
    if verify:
        assert read(out / "archive-checks.json")["result"] == result
    else:
        write(
            out / "archive-checks.json",
            dict(
                result=result,
                utc=now(),
                command=sys.orig_argv,
                wall_s=time.perf_counter() - start,
                source=sha256(source_file("e11_export.py")),
            ),
            replace=True,
        )
        progress(
            run, v["start_utc"], 1080, prod["events"][-1]["predictions_min"], "archives verified"
        )
    print("Full archive replay passed", result, flush=True)
    return result


if __name__ == "__main__":
    run = sys.argv[1]
    try:
        export(run)
    except BaseException:
        failure(run)
        raise
