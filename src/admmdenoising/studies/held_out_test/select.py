"""Replay exactly the eight development candidates from stored predictions. No optimization on audit."""

import sys
from collections import defaultdict

import numpy as np

from .data import (
    AUDIT,
    DEV,
    E09_RECORDS,
    REP,
    SEEDS,
    V6,
    V7,
    C,
    P,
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

BASE = [
    "raw",
    "frozen/single",
    "matched/frozen/k8/scalar",
    "matched/frozen/k8/firefly",
    "oidn/single",
    "matched/oidn/k8/scalar",
    "matched/oidn/k8/firefly",
    "1k-spatial/single",
    "drunet/single",
    "bm3d/single",
    "optix/single",
    "matched/1k-spatial/k8/scalar",
    "matched/1k-spatial/k8/pooled",
]


def registry(winner):
    """Build the evaluation roster from frozen, native and trained model records."""
    prior = read(V6 / "method-registry.json")
    hw = read(V6 / "run.json")["backend"]
    pool = {m["method"]: m for m in prior["methods"]}
    methods = []
    for a in BASE + ([winner] if winner in C["dev_aliases"] else []):
        v = pool[prior["aliases"][a]]
        m = v["model"]
        if m in hw["assets"]:
            ck = hw["assets"][m]["sha256"]
        elif m == "optix":
            ck = read(V7 / "hardware.json")["optix"]
        elif m == "bm3d":
            ck = "bm3d-3.0.9"
        elif m == "drunet":
            ck = read(V6 / "run.json")["local_files"]["drunet_color.pth"]
        else:
            assert m == "none"
            ck = None
        backend = {
            "oidn": "CPU OIDN 2.3.3 guided",
            "optix": "T4 OptiX guided",
            "none": "input",
            "bm3d": "CPU 3.0.9 LC",
        }.get(m, "DirectML RX 6800S")
        methods.append(
            dict(
                **v,
                alias=a,
                group=a,
                backend=backend,
                alpha_C=0.9 if m == "1k-spatial" else 0.0,
                training_seed=62026 if m.startswith("1k-") else None,
                checkpoint=ck,
                uses_reference=False,
            )
        )
    for model in read(E09_RECORDS / "model-registry.json")["models"]:
        assert model["status"] == "verified" and model["next_eligible"] == ["single", "firefly"]
        for solver in model["next_eligible"]:
            spec = model["solver"][solver]
            g = model["distribution"] + "-" + model["conditioning"]
            key = g + "/" + solver
            assert model["sigma_255"] == 15 and model["alpha_C"] == (
                0.9 if g.endswith("spatial") else 0
            )
            assert solver == "single" or spec == dict(alpha_W=0.9, rho=1.0, step=8)
            methods.append(
                dict(
                    model=model["id"],
                    method=model["id"] + "/" + solver,
                    alias=key,
                    group=key,
                    trajectory_id=model["id"] + "/" + solver,
                    conditioning=model["conditioning"],
                    solver=solver,
                    step=spec["step"],
                    training_seed=model["training_seed"],
                    sigma_255=15,
                    rho=spec.get("rho"),
                    alpha=spec.get("alpha_W"),
                    alpha_C=model["alpha_C"],
                    permutation=None,
                    uses_reference=False,
                    checkpoint=model["checkpoint_sha256"],
                    model_sha256=model["model_sha256"],
                    backend="PyTorch CPU FP32",
                )
            )
    assert (
        len({v["method"] for v in methods}) == len(methods) == 37 + int(winner in C["dev_aliases"])
    )
    for m in methods:
        s = m["model"]
        m["guides"] = "albedo+normal" if s in ("optix", "oidn") else "none"
        m["source"] = (
            "RGB+samples+albedo+normal+depth"
            if m["solver"] == "pooled"
            else (
                "RGB+samples"
                if m["solver"] == "firefly" or m["conditioning"] == "spatial"
                else "RGB"
            )
        )
    return methods


def choose(pool):
    """Rank eight complete candidates by error, then calls and comparable execution time."""
    assert len(pool) == 8 and all(v["cases"] == 60 and v["parents"] == 10 for v in pool)
    best = min(x["q"] for x in pool)
    tied = [x for x in pool if x["q"] <= best + C["tolerance"]]
    calls = min(x["calls"] for x in tied)
    tied = [x for x in tied if x["calls"] == calls]
    # Runtime breaks ties only within the same model and backend. Otherwise the stable identifier
    # decides independently of hardware speed.
    if len({x["backend"] for x in tied}) == 1 and len({x["model"] for x in tied}) == 1:
        return min(tied, key=lambda x: (x["time_s"], x["id"]))["id"]
    return min(x["id"] for x in tied)


def main():
    """Reconstruct the development decision and publish the resulting method roster."""
    history = run()
    dev = Reader(DEV)
    aliases = read(V6 / "method-registry.json")["aliases"]
    selected = {aliases[a]: a for a in C["dev_aliases"]}
    groups = [g + "/firefly" for g in C["groups"]]
    planned = {m["id"]: m for m in read(E09_RECORDS / "model-registry.json")["models"]}
    prior = read(V6 / "run.json")["backend"]["assets"]
    hold = defaultdict(dict)
    # The audit index is used only for bitwise implementation checks, never for ranking.
    audit = []
    for folder in (V6, E09_RECORDS):
        path = folder / "per-case.csv.gz"
        check(path, history["provenance"][path.as_posix()])
        for r in rows(path):
            assert r["split"] in ((DEV, AUDIT) if folder == V6 else (DEV,))
            if r["reference"] != "mean":
                continue
            k = r["method"]
            if folder == V6:
                if r["split"] == AUDIT:
                    if k in {aliases[a] for a in BASE + C["dev_aliases"]}:
                        audit.append(
                            {
                                n: r[n]
                                for n in (
                                    "case",
                                    "method",
                                    "input_digest",
                                    "prediction_sha256",
                                    "prediction",
                                    "array",
                                    "q",
                                    "rgb_rmse",
                                    "w_sha256",
                                    "c_sha256",
                                )
                            }
                        )
                    continue
                if k not in selected:
                    continue
                group = selected[k]
                seed = 0
                assert r["checkpoint"] == prior[r["model"]]["sha256"]
                backend = "OIDN CPU" if r["model"] == "oidn" else "DirectML RX 6800S"
            else:
                if k not in groups:
                    continue
                group = k
                seed = int(r["training_seed"])
                m = planned[f"{r['distribution']}-{seed}-{r['conditioning']}"]
                assert (
                    m["model_sha256"] == r["model_sha256"]
                    and m["checkpoint_sha256"] == r["checkpoint"]
                )
                assert float(r["rho"]) == 1 and int(r["step"]) == 8 and int(r["sigma_255"]) == 15
                backend = "PyTorch CPU FP32"
            assert (
                r["solver"] == "firefly"
                and r["status"] == "ok"
                and float(r.get("alpha_W", r.get("alpha"))) == 0.9
            )
            assert (group, seed) not in hold[r["case"]]
            hold[r["case"]][group, seed] = (r, backend)
    assert set(hold) == set(dev.by_case)
    checks = []
    want = {(a, 0) for a in selected.values()} | {(g, s) for g in groups for s in SEEDS}
    for e in dev.cases:
        case = hold[e["case"]]
        assert set(case) == want
        y = dev.load(e)["beauty"]
        h = digest(y)
        t = dev.targets(e)["mean"]
        rms = lambda p: float(np.sqrt(np.mean((p - t) ** 2)))
        den = rms(y)
        assert den > 0
        for (group, seed), (r, backend) in case.items():
            assert r["input_digest"] == h and all(
                r[k] == e[k]
                for k in ("parent", "family", "input_sha256", "ref_a_sha256", "ref_b_sha256")
            )
            p = P(r["prediction"])
            assert p.is_relative_to(P("artifacts/training/followups") / ("E09" if seed else "E06"))
            with np.load(p, allow_pickle=False) as z:
                a = z[r["array"]]
            assert (
                digest(a) == r["prediction_sha256"] and a.shape == y.shape and np.isfinite(a).all()
            )
            val = rms(a)
            assert (
                abs(val / den - float(r["q"])) < 1e-12 and abs(val - float(r["rgb_rmse"])) < 1e-12
            )
            checks.append(
                dict(
                    id=group,
                    seed=seed or None,
                    case=e["case"],
                    parent=e["parent"],
                    spp=e["spp"],
                    repeat=e["repeat"],
                    method=r["method"],
                    model=r["model"],
                    backend=backend,
                    rho=float(r["rho"]),
                    calls=int(r["step"]),
                    q=val / den,
                    rgb_rmse=val,
                    time_s=float(r["total_s"]),
                    prediction_sha256=digest(a),
                    input_digest=h,
                    checkpoint=r["checkpoint"],
                )
            )
    candidates = []
    for group in [*selected.values(), *groups]:
        data = [v for v in checks if v["id"] == group]
        meta = {k: data[0][k] for k in ("id", "calls", "rho", "model", "backend", "method")}
        assert all(all(v[k] == x for k, x in meta.items()) for v in data)
        stats = {}
        for k in ("q", "rgb_rmse", "time_s"):
            # There are exactly 3 repeats at each spp, and 1 or 3 equally weighted seeds per observation.
            parent = []
            for p in sorted({v["parent"] for v in data}):
                cases = sorted({v["case"] for v in data if v["parent"] == p})
                assert len(cases) == 6
                parent.append(
                    np.mean([np.mean([v[k] for v in data if v["case"] == case]) for case in cases])
                )
            stats[k] = float(np.mean(parent))
        candidates.append(
            dict(
                **meta,
                **stats,
                cases=len({v["case"] for v in data}),
                parents=len(parent),
                predictions=len(data),
            )
        )
    assert len(checks) == 960
    winner = choose(candidates)
    methods = registry(winner)
    audit = [a for a in audit if a["method"] in {m["method"] for m in methods}]
    assert len(audit) == (len(methods) - 24) * 120
    table(REP / "audit-parity-index.csv.gz", audit)
    table(REP / "dev-replay.csv.gz", checks)
    table(REP / "dev-pool.csv", candidates)
    write(REP / "method-registry.json", methods)
    choice = dict(
        pool=candidates,
        winner=winner,
        complete=True,
        split=DEV,
        criterion="Minimum parent-balanced mean q over both spp after averaging all paired seed scores. Ties <= 1e-7, fewer calls, comparable lower cost, stable ID.",
        predictions_recomputed_from_archives=960,
        extra_predictions=120 * (len(methods) - 37),
        sources=hashes(
            [
                P(__file__).relative_to(P.cwd()),
                V6 / "per-case.csv.gz",
                E09_RECORDS / "per-case.csv.gz",
                REP / "method-registry.json",
                REP / "dev-replay.csv.gz",
            ]
        ),
        **state(),
    )
    write(REP / "selection.json", choice)
    print(winner, [(c["id"], round(c["q"], 6)) for c in candidates], len(methods), state())


if __name__ == "__main__":
    main()
