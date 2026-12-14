"""Score only immutable local predictions and T4 receipts. Never send references to inference."""

import sys
import time
from collections import Counter

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.bright_dark_errors.metrics import Reference

from .data import (
    ART,
    AUDIT,
    LIMIT,
    REFS,
    REP,
    RUN,
    TEST,
    Reader,
    check,
    checked,
    digest,
    hashes,
    now,
    read,
    rows,
    sha256,
    state,
    table,
    write,
)
from .infer import REG, STAGES, accept, methods, stage_of

ALL = STAGES + ("optix",)
SIGNS = ("pos", "neg")
REGIONS = ["dim_rmse", "dim_bias", "highlight_mae", "highlight_bias"]
COUNTS = ["eligible_highlights", "lost_highlights"] + [
    k + "_" + s
    for s in SIGNS
    for k in ("raw", "output", "persistent", "new", "excess", "new_excess")
]
METRICS = ["q", "rgb_rmse", *REGIONS, *COUNTS]


def independent(y, z, t):
    # Rebuild both signs, reference masks, error measures and counts without the E08 implementation.
    """Recalculate linear errors and outlier counts directly from RGB arrays."""
    from admmdenoising.core.weights import LUMA

    raw = y.astype(float) - t
    d = z.astype(float) - t
    lum = np.einsum("ijk,k->ij", t, LUMA)
    a, b = raw @ LUMA, d @ LUMA
    cut = np.maximum(0.02, 0.5 * lum)
    low = lum <= np.percentile(lum, 25)
    high = lum >= np.percentile(lum, 99)
    correct = (np.abs(a) <= cut) & high
    e = float(np.sqrt(np.sum(d * d) / d.size))
    den = float(np.sqrt(np.sum(raw**2) / raw.size))
    v = dict(
        q=e / den if den else None,
        rgb_rmse=e,
        raw_rgb_rmse=den,
        dim_rmse=float(np.sqrt(np.mean(b[low] ** 2))),
        dim_bias=float(np.mean(b[low])),
        highlight_mae=float(np.mean(abs(b[high]))),
        highlight_bias=float(np.mean(b[high])),
        eligible_highlights=int(correct.sum()),
        lost_highlights=int((correct & (b < -cut)).sum()),
    )
    for sign, scale in (("pos", 1), ("neg", -1)):
        old = a * scale > cut
        new = b * scale > cut
        v.update(
            {
                k + "_" + sign: int(x.sum())
                for k, x in dict(raw=old, output=new, persistent=old & new, new=~old & new).items()
            }
        )
        excess = np.clip(b * scale - cut, 0, None)
        v["excess_" + sign] = float(excess.sum())
        v["new_excess_" + sign] = float(excess[~old].sum())
    return v


def check_metrics(z, y, refs, r):
    """Compare a score row with the independent calculation for that reference."""
    v = independent(y, z, refs[r["reference"]])
    for k, x in v.items():
        if x is None:
            assert r[k] in (None, "")
        else:
            assert np.isclose(x, float(r[k]), atol=2e-11, rtol=1e-11), (k, x, r[k])
    return len(v)


def score_case(e, y, refs, arrays, r, path, replay):
    """Validate prediction identity and score the same image against each reference."""
    assert r["inputs"]["beauty"] == digest(y)
    results = []
    traces = []
    fresh = 0
    for name, z in arrays.items():
        item = r["predictions"][name]
        assert (
            item["status"] == "ok"
            and digest(z) == item["prediction_sha256"]
            and not item["uses_reference"]
        )
        assert item["input_digest"] == digest(y)
        trace = item["trace"]
        assert len(trace) == item["step"] and [x["step"] for x in trace] == list(
            range(1, item["step"] + 1)
        )
        for x in trace:
            if item["step"] > 1:
                assert all(
                    np.isfinite(x[k]) and x[k] >= 0
                    for k in (
                        "primal_rms",
                        "dual_rms",
                        "x_change_rms",
                        "z_change_rms",
                        "u_change_rms",
                    )
                )
            traces.append(
                dict(
                    run=RUN,
                    split=e["split"],
                    case=e["case"],
                    method=name,
                    training_seed=item["training_seed"],
                    **x,
                )
            )
    for ref, t in refs.items():
        target = digest(t)
        s = Reference(y, t)
        for name, z in arrays.items():
            item = {k: v for k, v in r["predictions"][name].items() if k != "trace"}
            tr, metrics = s.score(z)
            assert all(tr["output_" + q] == tr["persistent_" + q] + tr["new_" + q] for q in SIGNS)
            assert not metrics["dim_empty"] and not metrics["highlight_empty"]
            assert all(np.isfinite(v) for d in (tr, metrics) for v in d.values() if v is not None)
            row = dict(
                run=RUN,
                **e,
                **item,
                reference=ref,
                target_sha256=target,
                prediction=path.as_posix(),
                array=name,
                archive_sha256=r["sha256"],
                **tr,
                **metrics,
            )
            if replay:
                fresh += check_metrics(z, y, refs, row)
            results.append(row)
    return results, traces, fresh


def process(split, stage):
    """Check a stage's receipts before scoring its cases on the requested split."""
    assert stage in ALL and split in (AUDIT, TEST)
    data = Reader(split)
    out = REP / split
    root = ART / split
    plan = out / (stage + "-plan.json")
    complete = out / (stage + "-complete.json")
    info = read(complete)
    assert info["plan"] == sha256(plan) and read(plan)["policy"]["lock"] == data.lock
    assert len(info["receipts"]) == 120
    spec = methods(stage)
    sources = hashes(
        [source_file(n + ".py") for n in ("e10_score", "e08_metrics", "e10_data", "e10_infer")]
        + [REG, complete, plan]
    )
    before = out / (stage + "-scoring.json")
    if before.exists():
        assert read(before)["sources"] == sources
    else:
        write(before, dict(sources=sources, command=sys.orig_argv, **state()))
    destination = root / "scored"
    destination.mkdir(parents=True, exist_ok=True)
    scores = []
    traces = []
    checks = 0
    begin = time.perf_counter()
    previous = None
    for i, e in enumerate(data.cases):
        assert time.time() < LIMIT
        check(root / stage / e["case"] / "receipt.json", info["receipts"][e["case"]])
        xs, r, path = accept(root, e, stage, info["plan"])
        if previous != e["parent"]:
            refs = data.targets(e)
            previous = e["parent"]
        b = data.load(e)
        assert r["inputs"] == {k: digest(v) for k, v in b.items()}
        for m in spec:
            item = r["predictions"][m["method"]]
            assert all(item[k] == v for k, v in m.items())
            if m["guides"] != "none":
                assert item["guide_digest"] == digest(b["normal"]) + ":" + digest(b["albedo"])
            assert item["input_digest"] == r["inputs"]["beauty"]
        sc, tr, n = score_case(e, b["beauty"], refs, xs, r, path, i in (0, 3, 119))
        checks += n
        scores.extend(sc)
        traces.extend(tr)
        if (i + 1) % 30 == 0:
            elapsed = time.perf_counter() - begin
            print(
                split,
                stage,
                i + 1,
                round(elapsed, 1),
                "s, left",
                round((119 - i) * elapsed / (i + 1), 1),
                state(),
                flush=True,
            )
    assert (
        len(scores)
        == len({(v["case"], v["reference"], v["method"]) for v in scores})
        == len(spec) * 360
    )
    assert len(traces) == 120 * sum(m["step"] for m in spec)
    sc = destination / (stage + ".csv")
    tr = destination / (stage + "-traces.csv")
    table(sc, scores)
    table(tr, traces)
    write(
        out / (stage + "-scored.json"),
        dict(
            scoring=sha256(before),
            tables=hashes([sc, tr]),
            scores=len(scores),
            traces=len(traces),
            independent_metric_checks=checks,
            zero_denominators=sum(v["zero_denominator"] for v in scores),
            elapsed_s=time.perf_counter() - begin,
            **state(),
        ),
    )


def collect(split):
    """Combine stage exports and verify that serialization preserved every score."""
    data = Reader(split)
    out = REP / split
    root = ART / split / "scored"
    methods_list = read(REG)
    ledger = []
    for stage in ALL:
        s = read(out / (stage + "-scored.json"))
        plan = out / (stage + "-scoring.json")
        check(plan, s["scoring"])
        checked(read(plan)["sources"])
        checked(s["tables"])
        ledger.append(s)
    scores = [v for stage in ALL for v in rows(root / (stage + ".csv"))]
    traces = [v for stage in ALL for v in rows(root / (stage + "-traces.csv"))]
    a = {(r["case"], r["reference"], r["method"]): r for r in scores}
    assert len(a) == len(scores) == len(data.cases) * 3 * len(methods_list)
    n = 0
    for e in data.cases:
        for ref in REFS:
            group = [a[e["case"], ref, m["method"]] for m in methods_list]
            assert (
                len(
                    {
                        (
                            v["input_digest"],
                            v["raw_rgb_rmse"],
                            v["target_sha256"],
                            v["dim_n"],
                            v["eligible_highlights"],
                            v["raw_pos"],
                            v["raw_neg"],
                        )
                        for v in group
                    }
                )
                == 1
            )
            assert all(
                v["uses_reference"] == "False" and v["status"] == "ok" and v["split"] == split
                for v in group
            )
            assert all((v["q"] == "") == (v["zero_denominator"] == "True") for v in group)
            for model in {v["model"] for v in group}:
                same = [v for v in group if v["model"] == model]
                assert (
                    len(
                        {
                            (v["c_sha256"], v["sigma_255"], v["checkpoint"], v["guide_digest"])
                            for v in same
                        }
                    )
                    == 1
                )
            assert (
                len({v["w_sha256"] for v in group if v.get("model_sha256") and v["step"] == "8"})
                == 1
            )
            for v in group:
                assert all(
                    int(v["output_" + k]) == int(v["new_" + k]) + int(v["persistent_" + k])
                    for k in SIGNS
                )
                n += 2
    # Check uniqueness and the expected number of steps together so a duplicate cannot hide a
    # missing solver update.
    assert (
        len(traces)
        == len({(v["case"], v["method"], v["step"]) for v in traces})
        == 120 * sum(m["step"] for m in methods_list)
    )
    table(out / "per-case.csv.gz", scores)
    table(out / "traces.csv.gz", traces)
    # Methods without a fitted checkpoint or iterative state have no such source columns.
    for name, original in (("per-case", scores), ("traces", traces)):
        for restored, source in zip(rows(out / (name + ".csv.gz")), original, strict=True):
            assert (
                all(source.get(k, "") == v for k, v in restored.items())
                and source.keys() <= restored.keys()
            )
    name = out / "coverage.json"
    result = dict(
        split=split,
        lock=data.lock,
        parents=20,
        cases=120,
        methods=len(methods_list),
        expected=120 * len(methods_list),
        attempted=len(scores) // 3,
        verified=len(scores) // 3,
        failed=0,
        deferred=0,
        missing=0,
        scores=len(scores),
        traces=len(traces),
        per_method=dict(Counter(r["method"] for r in scores if r["reference"] == "mean")),
        raw_zero=sum(r["zero_denominator"] == "True" and r["alias"] == "raw" for r in scores),
        independent_checks=sum(v["independent_metric_checks"] for v in ledger),
        same_mask_groups=360,
        output_total_checks=n,
        score_files=hashes([out / "per-case.csv.gz", out / "traces.csv.gz"]),
    )
    write(name, result)
    print(split, len(scores), len(traces), state())


if __name__ == "__main__":
    split = sys.argv[1]
    for stage in sys.argv[2:]:
        if stage == "collect":
            collect(split)
        else:
            process(split, stage)
