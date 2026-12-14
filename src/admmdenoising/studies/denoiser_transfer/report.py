"""Export the full matched ledger, paired intervals, families and failure cases."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .match import gzip_rows, rows_for
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    ID,
    LOCAL,
    REPORT,
    cases,
    read_json,
    save_csv,
    sha256,
    verify_lock,
    write_json,
)
from .stats import (
    BASE,
    EPS,
    METRICS,
    REFS,
    balances,
    gains,
    interval,
    pair_values,
    parent_groups,
    transfer_vote,
    verdict,
    win_counts,
)

COSTS = (
    "total_s",
    "setup_s",
    "warmup_s",
    "denoiser_s",
    "dominance_s",
    "variance_s",
    "pooled_s",
    "pooled_scale_s",
    "flat_s",
    "flat_scale_s",
    "preprocessing_s",
    "conditioning_s",
    "weight_s",
    "inference_s",
)
TRACE = (
    "step",
    "denoiser_seconds",
    "solver_seconds",
    "negative",
    "above_white",
    "clipped",
    "primal_rms",
    "dual_rms",
    "x_change_rms",
    "z_change_rms",
    "u_change_rms",
)
EXTRA = (
    "input_digest",
    "prediction_sha256",
    "w_sha256",
    "w_mean",
    "c_sha256",
    "group_sizes",
    "fraction_trimmed",
    "groups_removed_fraction",
    "pixels_trimmed",
    "source_run",
    "source_stage",
    "source_receipt",
    "source_alias",
    "status",
)


def subset_row(r, keys):
    """Project a record onto the columns needed by this export."""
    return {k: r.get(k) for k in keys}


def ledger(registry, lock, stats, tensors):
    """Link each physical prediction to its backend and fill the case score arrays."""
    assets = read_json(REPORT / "run.json")["backend"]["assets"]
    cols = {m["method"]: i for i, m in enumerate(registry["methods"])}
    aliases = defaultdict(list)
    for k, v in registry["aliases"].items():
        aliases[v].append(k)
    for split, stage in ((DEV, "matched"), (AUDIT, "locked")):
        data = np.full((len(cases(split)), len(REFS), len(cols), len(METRICS)), np.nan)
        tensors[split] = data
        for model in [*lock["supported"], "none"]:
            asset = assets.get("oidn" if model == "oidn-rgb" else model, {})
            ckpt = CFG["drunet_sha256"] if model == "drunet" else asset.get("sha256", "")
            if model == "optix":
                ckpt = (
                    read_json(REPORT / "optix-session.json")
                    .get("recovery", {})
                    .get("nvoptix_sha256", "driver supplied")
                )
            for i, (e, rec, folder) in enumerate(rows_for(model, stage)):
                for row in rec["results"]:
                    k = row["method"]
                    j = cols[k]
                    method = registry["methods"][j]
                    assert all(row[f] == v for f, v in method.items())
                    stats[split]["predictions"] += 1
                    stats[split]["source_" + row.get("source_run", "computed")] += 1
                    assert row["status"] == "ok" and len(row["scores"]) == 3
                    path = (folder / "arrays.npz").as_posix()
                    for ri, ref in enumerate(REFS):
                        stats[split]["scores"] += 1
                        score = row["scores"][ref]
                        stats[split]["zero_denominators"] += int(score["zero_denominator"])
                        for mask in ("dim", "highlight", "target_over"):
                            stats[split]["empty_" + mask] += int(score[mask + "_n"] == 0)
                        assert not np.isfinite(data[i, ri, j, 0])
                        data[i, ri, j] = [
                            score[name] if name in score else row[name] for name in METRICS
                        ]
                        yield {
                            **e,
                            **method,
                            "aliases": "|".join(aliases[k]),
                            "checkpoint": ckpt,
                            "training_seed": asset.get("training_seed"),
                            "reference": ref,
                            "prediction": path,
                            "array": row["array"],
                            **subset_row(row, COSTS + EXTRA),
                            **score,
                        }
        assert np.isfinite(data).all(), "Incomplete metric matrix. Do not use unpaired aggregates."


def traces(lock, stats, grid=False):
    """Export iteration diagnostics from matched, locked and optional grid runs."""
    for split, stage in ((DEV, "matched"), (AUDIT, "locked")):
        if grid and split != DEV:
            continue
        for model in [*lock["supported"], "none"]:
            if grid and model == "none":
                continue
            stages = ("direct", "grid", "boundary") if grid else (stage,)
            for part in stages:
                if not (REPORT / "stages" / f"{model}-{part}.json").exists():
                    assert part == "boundary"
                    continue
                for e, rec, _ in rows_for(model, part):
                    for tid, trace in rec["traces"].items():
                        for i, step in enumerate(trace):
                            assert step["step"] == i + 1 and all(
                                np.isfinite(v) for v in step.values() if v is not None
                            )
                            stats[split]["grid_steps" if grid else "steps"] += 1
                            yield dict(
                                split=split,
                                case=e["case"],
                                model=model,
                                stage=part,
                                trajectory=tid,
                                **subset_row(step, TRACE),
                            )


def summaries(registry, tensors):
    """Reduce each method's scores over balanced groups of observations."""
    for split, t in tensors.items():
        for scope, name, spp, ix in balances(cases(split)):
            if scope != "all":
                continue
            values = t[ix].mean(2).mean(1).mean(0)
            for ri, ref in enumerate(REFS):
                order = values[ri, :, 0].argsort(kind="stable")
                for rank, j in enumerate(order, 1):
                    m = registry["methods"][j]
                    yield dict(
                        split=split,
                        spp=spp,
                        reference=ref,
                        n=ix.size,
                        parents=len(ix),
                        rank=rank,
                        **m,
                        **dict(zip(METRICS, values[ri, j])),
                    )


def pair_record(split, reference, name, p):
    """Attach split, reference and contrast identifiers to a paired result."""
    return dict(
        split=split,
        reference=reference,
        contrast=name,
        kind=p["kind"],
        model=p["model"],
        k=p["k"],
        rho=p["rho"],
        primary=p["primary"],
        candidate="|".join(p["candidate"]),
        baseline="|".join(p["baseline"]),
        subtract="|".join(p["interaction"] or []),
    )


def pairs(registry, tensors, stats):
    """Join method columns into matched per-observation comparisons."""
    cols = {m["method"]: i for i, m in enumerate(registry["methods"])}
    definitions = list(registry["pairs"].values())
    for split, t in tensors.items():
        entries = cases(split)
        controls = [pair_values(t[:, ri], cols, definitions) for ri in range(len(REFS))]
        # Compare signs within each case before reducing by scene. Opposite changes on two frames
        # could otherwise cancel in a scene mean.
        signs = np.array([np.sign(a - b) for a, b, _ in controls])
        flips = np.any(signs != signs[0], axis=0)
        for ref, (a, b, ranges) in zip(REFS, controls):
            for j, (label, p) in enumerate(registry["pairs"].items()):
                info = pair_record(split, ref, label, p)
                for i, e in enumerate(entries):
                    r = {**info, **subset_row(e, ("family", "parent", "case", "spp", "repeat"))}
                    r["reference_changes"] = "|".join(k for k, f in zip(METRICS, flips[i, j]) if f)
                    r["absolute_worse"] = a[i, j, 1] > b[i, j, 1]
                    r["dim_worse"] = a[i, j, 2] > b[i, j, 2]
                    r["highlight_worse"] = a[i, j, 3] > b[i, j, 3]
                    for h, key in enumerate(METRICS[:BASE]):
                        r["candidate_" + key] = a[i, j, h]
                        r["baseline_" + key] = b[i, j, h]
                        r["delta_" + key] = a[i, j, h] - b[i, j, h]
                        r["shuffle_min_" + key] = ranges[j][0][i, h] if j in ranges else None
                        r["shuffle_max_" + key] = ranges[j][1][i, h] if j in ranges else None
                    stats[split]["pairs"] += 1
                    yield r


def effects(registry, tensors, global_rows, sensitivity):
    """Detailed paired summaries. All-split CIs use a shared parent draw matrix."""
    cols = {m["method"]: i for i, m in enumerate(registry["methods"])}
    definitions = list(registry["pairs"].values())
    indices = np.array([cols[v["candidate"][0]] for v in definitions])
    bases = np.array([cols[v["baseline"][0]] for v in definitions])
    for split, t in tensors.items():
        entries = cases(split)
        stacked = [pair_values(t[:, i], cols, definitions)[:2] for i in range(3)]
        for scope, name, spp, ix in balances(entries):
            broad = scope == "all"
            order = ix.reshape(-1)
            signs = []
            directions = []
            for ri, ref in enumerate(REFS):
                a, b = stacked[ri]
                ap, bp = (v[ix].mean(2).mean(1) for v in (a, b))
                ma, mb = ap.mean(0), bp.mean(0)
                deltas = ma - mb
                directions.append(deltas[:, 0])
                ratio = gains(ma, mb)
                obs = win_counts(a[order, :, 0] - b[order, :, 0])
                parent = win_counts(ap[:, :, 0] - bp[:, :, 0])
                # Preserve small sign changes too. The tie tolerance applies to
                # wins and family votes, independently of this sensitivity flag.
                signed = np.sign(deltas)
                signs.append(signed)
                limits = [interval(ap[:, :, k], bp[:, :, k]) for k in range(4)] if broad else []
                for j, (label, p) in enumerate(registry["pairs"].items()):
                    c, d = registry["methods"][indices[j]], registry["methods"][bases[j]]
                    r = (
                        pair_record(split, ref, label, p)
                        if broad
                        else dict(split=split, reference=ref, contrast=label)
                    )
                    r.update(
                        scope=scope,
                        name=name,
                        spp=spp,
                        observations=len(order),
                        parents=len(ap),
                        wins=obs[0][j],
                        ties=obs[1][j],
                        losses=obs[2][j],
                        parent_wins=parent[0][j],
                        parent_ties=parent[1][j],
                        parent_losses=parent[2][j],
                    )
                    if broad:
                        r.update(
                            calls=c["step"],
                            baseline_calls=d["step"],
                            candidate_rho=c["rho"],
                            baseline_rho=d["rho"],
                            sigma_255=c["sigma_255"],
                            access="see input-access.csv",
                            candidate_s=float(
                                t[order, ri, indices[j], METRICS.index("total_s")].mean()
                            ),
                            baseline_s=float(
                                t[
                                    order,
                                    ri,
                                    [cols[k] for k in p["baseline"]][0],
                                    METRICS.index("total_s"),
                                ].mean()
                            ),
                        )
                        if len(p["baseline"]) > 1:
                            r["baseline_s"] = float(
                                t[order, ri][
                                    :, [cols[k] for k in p["baseline"]], METRICS.index("total_s")
                                ].mean()
                            )
                    for h, key in enumerate(METRICS[:BASE]):
                        if broad:
                            r["candidate_" + key] = ma[j, h]
                            r["baseline_" + key] = mb[j, h]
                        r["delta_" + key] = deltas[j, h]
                        if h < 4:
                            r["gain_" + key] = ratio[j, h] if not p["interaction"] else None
                            if broad:
                                for metric, val in zip(
                                    ("lo_delta_", "hi_delta_", "lo_gain_", "hi_gain_"),
                                    limits[h][:, j],
                                ):
                                    r[metric + key] = (
                                        None if "gain_" in metric and p["interaction"] else val
                                    )
                    if broad:
                        r.update(
                            quality=verdict(deltas[j, 0], *limits[0][:2, j]),
                            absolute_worse=bool(deltas[j, 1] > 0),
                            dim_worse=bool(deltas[j, 2] > 0),
                            highlight_worse=bool(deltas[j, 3] > 0),
                            lost_more=bool(deltas[j, 6] > 0),
                            dim_abs_bias_worse=bool(abs(ma[j, 4]) > abs(mb[j, 4])),
                            highlight_abs_bias_worse=bool(abs(ma[j, 5]) > abs(mb[j, 5])),
                        )
                        global_rows[split, ref, spp, label] = r
                    else:
                        yield r
            changes = np.any(np.stack(signs) != signs[0], axis=0)
            for j, label in enumerate(registry["pairs"]):
                fields = "|".join(k for k, x in zip(METRICS, changes[j]) if x)
                if broad:
                    for ref in REFS:
                        global_rows[split, ref, spp, label]["reference_changes"] = fields
                if broad or fields:
                    sensitivity.append(
                        dict(
                            split=split,
                            scope=scope,
                            name=name,
                            spp=spp,
                            contrast=label,
                            changes=fields,
                            **{
                                f"delta_{ref}_q": float(delta[j])
                                for ref, delta in zip(REFS, directions)
                            },
                        )
                    )


def export_reports(registry, lock, tensors):
    """Write the registered claims, guide comparisons and sensitivity summaries."""
    global_rows = {}
    sensitivity = []
    gzip_rows(REPORT / "by-group.csv.gz", effects(registry, tensors, global_rows, sensitivity))
    save_csv(REPORT / "reference-sensitivity.csv", sensitivity)
    save_csv(REPORT / "effects.csv", global_rows.values())
    transfer = []
    short = []
    guides = []
    ablations = []
    pipelines = []
    robust = []
    model_keys = {m["method"]: m for m in registry["methods"]}
    for (split, ref, spp, label), r in global_rows.items():
        kind = r["kind"]
        if kind in ("matched", "fixed"):
            if label.endswith(("/iteration", "/net", "/weighting", "/guided-once")):
                short.append(r)
            if label.endswith(
                (
                    "/pooled-firefly",
                    "/pooled-shuffle",
                    "/pooled-flat",
                    "/firefly-shuffle",
                    "/weighting",
                    "/firefly-scalar",
                )
            ):
                ablations.append(r)
        if kind == "guides":
            guides.append(r)
        if kind == "optimized":
            pipelines.append(r)
        if kind in ("standalone", "robust", "previous"):
            robust.append(r)
    for name, rows in [
        ("three-claims", short),
        ("oidn-guides", guides),
        ("pooled-ablations", ablations),
        ("independent", pipelines),
        ("controls", robust),
    ]:
        save_csv(REPORT / (name + ".csv"), rows)
    for family, m in CFG["representatives"].items():
        label = f"matched/{m}/k8/weighting"
        info = dict(family=family, category="classical" if m == "bm3d" else "neural", model=m)
        if m not in lock["supported"]:
            transfer.append(
                dict(
                    **info,
                    status="unsupported",
                    reason=lock["excluded"][m],
                    observations=0,
                    parents=0,
                )
            )
            continue
        row = global_rows[AUDIT, "mean", 0, label]
        out = dict(row, **info, status="complete", reason="")
        for k in (
            "iteration",
            "net",
            "guided-once",
            "pooled-firefly",
            "pooled-shuffle",
            "pooled-flat",
        ):
            other = global_rows[AUDIT, "mean", 0, f"matched/{m}/k8/{k}"]
            out[k + "_delta_q"] = other["delta_q"]
            out[k + "_gain_q"] = other["gain_q"]
        for ref in ("A", "B"):
            out["delta_" + ref] = global_rows[AUDIT, ref, 0, label]["delta_q"]
        transfer.append(out)
    save_csv(REPORT / "transfer.csv", transfer)
    decision = dict(
        all=transfer_vote(transfer),
        neural=transfer_vote([r for r in transfer if r["category"] == "neural"]),
        excluded=lock["excluded"],
        criterion=lock["criterion"],
    )
    write_json(REPORT / "decision.json", decision)
    print(decision, flush=True)


def report():
    """Verify coverage and assemble the complete transfer analysis from saved cases."""
    lock = verify_lock()
    reg = read_json(REPORT / "method-registry.json")
    stats = {DEV: Counter(), AUDIT: Counter()}
    tensors = {}
    gzip_rows(REPORT / "per-case.csv.gz", ledger(reg, lock, stats, tensors))
    print("per-case", stats, flush=True)
    gzip_rows(REPORT / "traces.csv.gz", traces(lock, stats))
    gzip_rows(REPORT / "grid-traces.csv.gz", traces(lock, stats, True))
    save_csv(REPORT / "summary.csv", summaries(reg, tensors))
    gzip_rows(REPORT / "paired.csv.gz", pairs(reg, tensors, stats))
    for split, counts in stats.items():
        counts.update(cases=len(cases(split)))
        for k, v in lock["expected"][split].items():
            assert counts[k] == v
    print("coverage", stats, flush=True)
    export_reports(reg, lock, tensors)
    write_json(
        REPORT / "coverage.json",
        dict(
            expected=lock["expected"],
            actual=stats,
            actual_methods=len(reg["methods"]),
            actual_aliases=len(reg["aliases"]),
            actual_contrasts=len(reg["pairs"]),
            complete=lock["supported"],
            unsupported=lock["excluded"],
            failed=[],
        ),
    )


if __name__ == "__main__":
    report()
