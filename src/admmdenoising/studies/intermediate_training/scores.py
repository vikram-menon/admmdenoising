"""E08 array scores for E09, with a development-only join to verified E06 archives."""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from admmdenoising.paths import archive_run_id, source_file
from admmdenoising.studies.bright_dark_errors.metrics import DisplayReference, Reference

from .data import (
    ART,
    CFG,
    REPORT,
    V6,
    WEIGHTS,
    budget,
    check,
    digest,
    entries,
    immutable,
    load,
    read_json,
    read_rows,
    sha256,
    stage,
    targets,
    verify,
)

PREV = Path("artifacts/training/followups/E06") / archive_run_id(V6) / "frozen/matched"
HIST = (
    "rgb_rmse",
    "raw_rgb_rmse",
    "q",
    "dim_rmse",
    "dim_bias",
    "highlight_rmse",
    "highlight_bias",
    "dim_n",
    "highlight_n",
    "lost_highlights",
)


def score(images, raw, refs):
    """Evaluate every image against the shared reference trio and time scoring separately."""
    check(list(refs) == ["mean", "A", "B"], "Reference order")
    start = perf_counter()
    out = []
    for name, t in refs.items():
        ev, view = Reference(raw, t), DisplayReference(t)
        for key, z in images.items():
            tr, reg = ev.score(z)
            disp = view.score(z)
            check(
                tr["pixels"] == 65536
                and not reg["zero_denominator"]
                and not (reg["dim_empty"] or reg["highlight_empty"]),
                "Mask/denominator",
            )
            check(
                all(np.isfinite(v) for d in (reg, tr, disp) for v in d.values() if v is not None),
                "Score",
            )
            out.append(dict(key=key, reference=name, **tr, **reg, **disp))
    return out, perf_counter() - start


def frozen_index():
    """Build a development-only index into the verified frozen E06 predictions."""
    from admmdenoising.studies.pooled_variance.maps import Maps

    dev = {e["case"]: e for e in entries("dev-v2")}
    files = [
        "method-registry.json",
        "per-case.csv.gz",
        "stages/frozen-matched.json",
        "cases.json",
        "selected-by-k.json",
        "lock.json",
    ]
    hashes = read_json(V6 / "closeout.json")["sha256"]
    checked = {f: verify(V6 / f, hashes[(V6 / f).as_posix()]) for f in files}
    reg = read_json(V6 / "method-registry.json")
    sel = read_json(V6 / "selected-by-k.json")["frozen"]["per_k"]["8"]["scalar"]
    check(
        sel["eligible"]
        and sel["rho"] == 0.75
        and sel["sigma_255"] == 10
        and sel["observations"] == 60,
        "Center",
    )
    chosen = {reg["aliases"][alias]: alias for alias in CFG["frozen"]}
    methods = {m["method"]: m for m in reg["methods"] if m["method"] in chosen}
    check(
        set(m["solver"] for m in methods.values()) == set(CFG["solvers"]) and len(methods) == 3,
        "Methods",
    )
    for k, m in methods.items():
        check(
            m["sigma_255"] == 10
            and m["model"] == "frozen"
            and m["conditioning"] == "uniform"
            and m["permutation"] is None
            and (m["step"], m["rho"], m["alpha"])
            == {"single": (1, None, None), "scalar": (8, 0.75, 0), "firefly": (8, 0.75, 0.9)}[
                m["solver"]
            ],
            k,
        )
    # Restrict the earlier study to development cases before looking up any cached predictions.
    prior = {e["case"]: e for e in read_json(V6 / "cases.json")["dev-v2"]}
    check(len(prior) == 60 and prior.keys() == dev.keys(), "Dev alignment")
    for case, e in prior.items():
        check(
            all(e[k] == v for k, v in dev[case].items() if k in e) and e["layout"] == e["parent"],
            case,
        )
    h = stage(
        "frozen",
        [source_file("e09_scores.py"), source_file("e05_maps.py"), source_file("e04_methods.py")],
        e06=checked,
        methods=methods,
        aliases=chosen,
    )
    index = {}
    for row in read_rows(V6 / "per-case.csv.gz"):
        k = row["method"]
        if row["split"] != "dev-v2" or k not in methods:
            continue
        case, ref = row["case"], row["reference"]
        check(
            row["status"] == "ok"
            and chosen[k] in row["aliases"].split("|")
            and row["checkpoint"] == sha256(WEIGHTS)
            and row["prediction"] == (PREV / case / "arrays.npz").as_posix(),
            k,
        )
        check(all(row[key] == str(val) for key, val in prior[case].items()), case)
        check(
            all(row[key] == ("" if val is None else str(val)) for key, val in methods[k].items()), k
        )
        check((case, k, ref) not in index and ref in CFG["references"], k)
        index[case, k, ref] = row
    check(len(index) == 540, "Missing frozen rows")
    return dev, prior, methods, index, read_json(V6 / "stages/frozen-matched.json"), h


def frozen_case(case, inputs):
    """Validate the matching frozen output and rescore it with the training study metrics."""
    from admmdenoising.studies.pooled_variance.maps import Maps

    dev, prior, methods, idx, receipts, plan = inputs
    t0 = perf_counter()
    e = dev[case]
    bundle, refs = load(e, "dev-v2"), targets(e, "dev-v2")
    raw, maps = bundle["beauty"], Maps(bundle, need_pool=False)
    d = PREV / case
    receipt = verify(d / "receipt.json", receipts["records"][case])
    record = verify(d / "record.json", read_json(d / "receipt.json")["sha256"])
    rec = read_json(d / "record.json")
    check(rec["metadata"] == dict(entry=prior[case], schedule_sha256=receipts["plan"]), case)
    check(rec["target_sha256"] == {k: digest(t) for k, t in refs.items()}, case)
    path = d / "arrays.npz"
    archive = verify(path, rec["arrays_sha256"])
    check(path.stat().st_size == rec["bytes"], case)
    by_id = {r["method"]: r for r in rec["results"]}
    images, meta = {}, {}
    with np.load(path, allow_pickle=False) as z:
        check(
            len(by_id) == len(rec["results"])
            and set(z.files) == {r["array"] for r in by_id.values()},
            case,
        )
        for k, m in methods.items():
            r = by_id[k]
            w = maps.weight(m["solver"], m["rho"], m["alpha"]) if m["rho"] else None
            check(
                all(r[a] == v for a, v in m.items())
                and r["input_digest"] == digest(raw)
                and r["w_sha256"] == (digest(w) if w is not None else None)
                and r["c_sha256"] is None,
                k,
            )
            x = z[r["array"]]
            check(
                x.shape == raw.shape
                and x.dtype == np.float32
                and np.isfinite(x).all()
                and digest(x) == r["prediction_sha256"]
                and r["array"] == digest(x)[:24],
                k,
            )
            images[k] = x
            for ref in refs:
                row = idx[case, k, ref]
                check(
                    all(
                        (r[a] or "") == row[a]
                        for a in (
                            "array",
                            "input_digest",
                            "prediction_sha256",
                            "w_sha256",
                            "c_sha256",
                        )
                    ),
                    case,
                )
            meta[k] = dict(
                **m,
                checkpoint=row["checkpoint"],
                prediction=row["prediction"],
                prediction_sha256=digest(x),
                array=r["array"],
                input_digest=digest(raw),
                source_total_s=float(row["total_s"]),
                w_sha256=r["w_sha256"],
            )
    rows, seconds = score(images, raw, refs)
    errors = []
    for r in rows:
        k, ref = r["key"], r["reference"]
        for field in HIST:
            old = float(idx[case, k, ref][field])
            check(old == by_id[k]["scores"][ref][field], field)
            errors.append(abs(old - r[field]))
    check(max(errors) < 1e-12, case)
    return dict(
        plan=plan,
        entry=e,
        metadata=meta,
        archive=archive,
        record=record,
        receipt=receipt,
        rows=rows,
        max_abs_error=max(errors),
    ), dict(score_s=seconds, elapsed=perf_counter() - t0)


def process(pilot):
    """Resume pilot or full rescoring of the archived frozen baseline."""
    cv2.setNumThreads(1)
    data = frozen_index()
    cases = list(data[0])
    logs = {}
    for i, case in enumerate(cases):
        if pilot and i not in (0, 3):
            continue
        if i % 12 == 0:
            print(i, case, budget(), flush=True)
        d = ART / "frozen" / case
        if not (d / "receipt.json").exists():
            res, times = frozen_case(case, data)
            h = immutable(d / "scores.json", res)
            immutable(d / "receipt.json", dict(sha256=h, plan=data[-1], **times))
        r = read_json(d / "receipt.json")
        verify(d / "scores.json", r["sha256"])
        check(r["plan"] == data[-1], case)
        out = read_json(d / "scores.json")
        check(len(out["rows"]) == 9 and out["entry"] == data[0][case], case)
        logs[case] = dict(**r, archive=out["archive"], error=out["max_abs_error"])
    info = dict(
        cases=len(logs),
        scored=len(logs) * 9,
        seconds=sum(r["score_s"] for r in logs.values()),
        max_difference=max(r["error"] for r in logs.values()),
    )
    info["projected_trained_scoring_s"] = info["seconds"] / info["scored"] * 6480
    print(info)
    p = REPORT / ("scoring-pilot.json" if pilot else "frozen-verification.json")
    if not p.exists():
        immutable(p, dict(**info, logs=logs, **budget()))
    check(read_json(p)["logs"] == logs, p)


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    check(action in ("pilot", "frozen"), action)
    process(action == "pilot")
