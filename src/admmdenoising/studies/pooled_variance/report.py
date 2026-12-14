"""Read back verified E05 records. Equal-weight parents, paired cases and reference checks."""

import csv
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.run import read_case

from .data import ART, REPORT, ROOT, read_inputs, read_json, sha256, write_json
from .design import CFG, transfer
from .metrics import save_csv
from .pilot import release_check

METRICS = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "highlight_rmse",
    "dark_rmse",
    "zero_miss_rmse",
    "zero_dark_rmse",
    "shadow_rmse",
)
COUNTS = (
    "zero_miss_n",
    "zero_dark_n",
    "dark_n",
    "shadow_n",
    "dim_negative",
    "changed_n",
    "changed_highlight_n",
    "lost_highlights",
    "highlight_n",
    "raw_positive",
)
SUMMARY = (*METRICS, "raw_rgb_rmse", "dim_bias", "highlight_bias", "total_s", "dominance", "zero_n")
HDR = (
    "ref_energy_over_pct",
    "removed_pct",
    "raw_over_pct",
    "target_over_pct",
    "both_over_pct",
    "input_only_pct",
    "target_only_pct",
    *(
        m + "_rgb_rmse"
        for m in (
            "raw_over",
            "raw_under",
            "target_over",
            "target_under",
            "both_over",
            "input_only",
            "target_only",
        )
    ),
)
LOCS = ("all", "family", "parent", "integrator")
KEYS = ("split", "family", "parent", "spp", "repeat", "case", "integrator", "unresolved")


def avg(v):
    """Average available measurements and leave an empty group undefined."""
    a = [x for x in v if x is not None]
    return sum(a) / len(a) if a else None


def delta(a, b):
    """Subtract paired scores only when both observations are defined."""
    return None if a is None or b is None else a - b


def win(v):
    """Classify candidate-minus-baseline error with a tolerance for ties."""
    return "NA" if v is None else "win" if v < -CFG["tie"] else "loss" if v > CFG["tie"] else "tie"


def scopes(e):
    """Yield reporting groups and sample budgets containing this case."""
    for scope in LOCS:
        for s in (0, e["spp"]):
            yield scope, "all" if scope == "all" else e[scope], s


def balanced(rows, key):
    # Explicit nesting matters for regions with no eligible pixels.
    """Average within scenes before giving each parent equal influence."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["parent"], r["spp"]].append(r[key])
    by_scene = defaultdict(list)
    for (parent, _), values in groups.items():
        by_scene[parent].append(avg(values))
    return avg(avg(v) for v in by_scene.values())


def ci(duos):
    """Bootstrap paired scene means for absolute differences and relative gains."""
    if len(duos) < 2:
        return None, None, None, None
    a = np.array(duos)
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    # Sample entire candidate-baseline pairs so both sides see exactly the same scenes.
    scores = a[rng.integers(len(a), size=(CFG["bootstrap"]["draws"], len(a)))].mean(1)
    low, high = np.quantile(scores[:, 0] - scores[:, 1], [0.025, 0.975])
    ok = scores[:, 1] != 0
    gl, gh = (
        np.quantile(100 * (1 - scores[ok, 0] / scores[ok, 1]), [0.025, 0.975])
        if ok.any()
        else (None, None)
    )
    return low, high, gl, gh


class Tables:
    """Stream several report tables while tracking their column order and completion."""

    def __init__(self, out, stack):
        """Register the output folder and shared lifetime of the table streams."""
        self.out = out
        self.stack = stack
        self.writers = {}
        self.count = Counter()

    def emit(self, file, row):
        """Initialize each writer from its first row and append matching records."""
        if file not in self.writers:
            stream = self.stack.enter_context(
                (self.out / (file + ".pending")).open("w", encoding="utf-8", newline="")
            )
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            self.writers[file] = writer
        self.writers[file].writerow(row)
        self.count[file] += 1

    def finish(self):
        """Finalize the tables after all rows have been emitted."""
        for file in self.writers:
            (self.out / (file + ".pending")).replace(self.out / (file + ".csv"))


def pairs(group, registry, ref, case):
    """Match physical method scores through registry aliases for one case and reference."""
    for label, (a, b) in registry["pairs"].items():
        cand = group[a]
        shuffled = isinstance(b, list)
        controls = [group[v] for v in b] if shuffled else [group[b]]
        bs = controls[0]
        assert all(
            c["reference"] == ref
            and c["input_digest"] == cand["input_digest"]
            and c["scores"][ref]["raw_rgb_rmse"] == cand["scores"][ref]["raw_rgb_rmse"]
            for c in controls
        )
        pool = label.startswith("pool/")
        if pool and label.split("/")[-1] in (
            "pooled-scalar",
            "pooled-firefly",
            "pooled-flat",
            "pooled-histogram",
            "pooled-shuffle",
            "histogram-firefly",
        ):
            assert all(
                (c["step"], c["rho"], c["c_sha256"])
                == (cand["step"], cand["rho"], cand["c_sha256"])
                for c in controls
            )
        if shuffled:
            assert len(controls) == 5 and [c["permutation"] for c in controls] == CFG["shuffles"]
        sq = [b["scores"][ref]["q"] for b in controls if b["scores"][ref]["q"] is not None]
        row = {
            **case,
            "reference": ref,
            "contrast": label,
            "candidate": a,
            "baseline": "shuffle-mean" if shuffled else b,
            "k": cand["step"],
            "rho": cand["rho"],
            "dominance": cand["scores"][ref]["dominance"],
            "zero_n": cand["scores"][ref]["zero_n"],
            "shuffle_min_q": min(sq) if shuffled and sq else None,
            "shuffle_max_q": max(sq) if shuffled and sq else None,
        }
        for k in METRICS:
            va = cand["scores"][ref][k]
            vb = avg(x["scores"][ref][k] for x in controls)
            row["candidate_" + k] = va
            row["baseline_" + k] = vb
            row["delta_" + k] = delta(va, vb)
        row["outcome"] = win(row["delta_q"])
        if label.endswith("/cap-direct") and cand["scores"][ref]["changed_n"] == 0:
            assert cand["prediction_sha256"] == bs["prediction_sha256"] and row["outcome"] in (
                "tie",
                "NA",
            )
        detail = dict(
            seeds="|".join(str(x["permutation"]) for x in controls if x["permutation"] is not None),
            candidate_map=cand["w_sha256"],
            baseline_maps="|".join(x["w_sha256"] or "" for x in controls),
            c_sha256=cand["c_sha256"],
            candidate_seed=cand["permutation"],
        )
        yield row, detail if pool else None


def reduce_pairs(groups, tables, signs):
    """Reduce paired differences with and without unresolved reference cases."""
    for (split, ref, label, scope, unit, spp), rows in groups.items():
        header = dict(split=split, reference=ref, contrast=label, scope=scope, unit=unit, spp=spp)
        for qa in ["all", "resolved"] if scope == "all" else ["all"]:
            keep = rows if qa == "all" else [v for v in rows if not v["unresolved"]]
            if not keep:
                continue
            per = defaultdict(list)
            for v in keep:
                if v["delta_q"] is not None:
                    per[v["parent"]].append(v)
            parent_scores = {
                p: (balanced(t, "candidate_q"), balanced(t, "baseline_q")) for p, t in per.items()
            }
            duos = [parent_scores[k] for k in sorted(parent_scores)]
            outcomes = Counter(r["outcome"] for r in keep)
            parent_wins = Counter(win(x - y) for x, y in duos)
            out = {
                **header,
                "qa": qa,
                "n": len(keep),
                "parents": len(parent_scores),
                **{k: outcomes[k] for k in ("win", "tie", "loss", "NA")},
                **{"parent_" + k: parent_wins[k] for k in ("win", "tie", "loss")},
            }
            for k in METRICS:
                valid = [v for v in keep if v["delta_" + k] is not None]
                a, b = [balanced(valid, side + "_" + k) for side in ("candidate", "baseline")]
                out.update(
                    {
                        "n_" + k: len(valid),
                        "candidate_" + k: a,
                        "baseline_" + k: b,
                        "delta_" + k: delta(a, b),
                        "gain_" + k: 100 * (1 - a / b) if a is not None and b else None,
                    }
                )
            if scope == "all" and spp == 0:
                out["lo_q"], out["hi_q"], out["lo_gain"], out["hi_gain"] = ci(duos)
                names = sorted(
                    parent_scores, key=lambda p: parent_scores[p][0] - parent_scores[p][1]
                )
                out["worst_parent"] = names[-1] if names else None
                out["worst_delta_q"] = delta(*parent_scores[names[-1]]) if names else None
            else:
                out.update(
                    lo_q=None,
                    hi_q=None,
                    lo_gain=None,
                    hi_gain=None,
                    worst_parent=None,
                    worst_delta_q=None,
                )
            assert sum(outcomes.values()) == len(keep)
            tables.emit("gains", out)
            if label.startswith("pool/"):
                tables.emit("pooled-summary", out)
            if qa == "all":
                signs[split, label, scope, unit, spp][ref] = (out["delta_q"], out["delta_rgb_rmse"])


def summaries(rows, tables):
    """Write method summaries for each split, group, budget and scoring target."""
    for (split, ref, method, scope, unit, spp), group in rows.items():
        base = dict(
            split=split,
            reference=ref,
            method=method,
            scope=scope,
            unit=unit,
            spp=spp,
            n=len(group),
            parents=len({r["parent"] for r in group}),
        )

        def mean(key):
            """Return a group mean only when every row supplies the metric."""
            if all(r[key] is not None for r in group):
                return avg(r[key] for r in group)
            return balanced(group, key)

        tables.emit(
            "summary",
            {
                **base,
                **{k: mean(k) for k in SUMMARY},
                **{k: sum(r[k] for r in group) for k in COUNTS},
            },
        )
        tables.emit("hdr-summary", {**base, **{k: mean(k) for k in HDR}})


def report(stages, registry, out):
    """Validate stage schedules and build the method, contrast and diagnostic tables."""
    release_check()
    out.mkdir(exist_ok=True, parents=True)
    plan = read_json(REPORT / "split-seeds.json")
    db = {r["id"]: r for r in read_json(ROOT / "dataset.json")["layouts"]}
    recs = {r["id"]: r for r in plan["parents"]}
    env = read_json(
        REPORT / ("transfer-environment.json" if "audit" in stages else "smoke-environment.json")
    )
    assets = env["backend"]["assets"]
    mset = {m["method"] for m in registry["methods"]}
    assert len(mset) == len(registry["methods"])
    signs = defaultdict(dict)
    observations = verified = zeros = logical = 0
    counts = Counter()
    with ExitStack() as stack:
        tables = Tables(out, stack)
        for stage in stages:
            path = REPORT / (stage + "-plan.json")
            schedule = read_json(path)
            receipts = read_json(REPORT / (stage + "-receipts.json"))
            assert schedule["methods"] == registry["methods"] and receipts["plan_sha256"] == sha256(
                path
            )
            entries = schedule["entries"]
            assert len(entries) == len({e["case"] for e in entries}) == len(receipts["records"])
            assert set(Counter(e["parent"] for e in entries).values()) == {6}
            if stage == "audit":
                assert schedule["lock_sha256"] == sha256(REPORT / "lock.json")
                assert read_json(REPORT / "lock.json")["selection"] == sha256(
                    REPORT / "selection.json"
                )
            observations += len(entries)
            for ref in ("mean", "A", "B"):
                groups, by_pair = defaultdict(list), defaultdict(list)
                for e in entries:
                    assert e["split"] == ("audit-v2" if stage == "audit" else "dev-v2")
                    assert e["manifest_sha256"] == db[e["parent"]]["manifest_sha256"]
                    folder = ART / stage / e["case"]
                    assert sha256(folder / "receipt.json") == receipts["records"][e["case"]]
                    record = read_case(
                        folder,
                        dict(
                            entry=e,
                            schedule_sha256=receipts["plan_sha256"],
                            env=schedule["environment_sha256"],
                        ),
                        verify=ref == "mean",
                    )
                    rows = {r["method"]: r for r in record["results"]}
                    assert len(rows) == len(record["results"]) and set(rows) == mset
                    case = {k: e[k] for k in KEYS}
                    if ref == "mean":
                        _, targets = read_inputs(
                            recs[e["parent"]], e["spp"], e["repeat"], db[e["parent"]]
                        )
                        with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
                            assert set(arrays.files) == {m["array"] for m in rows.values()}
                            for m in rows.values():
                                z = arrays[m["array"]]
                                assert digest(z) == m["prediction_sha256"]
                                for key, t in targets.items():
                                    assert (
                                        np.sqrt(np.mean((z - t) ** 2))
                                        == m["scores"][key]["rgb_rmse"]
                                    )
                                    verified += 1
                        for tid, trace in record["traces"].items():
                            assert len(trace) == max(
                                m["step"] for m in rows.values() if m["trajectory_id"] == tid
                            )
                            for t in trace:
                                tables.emit(
                                    "traces",
                                    {
                                        **case,
                                        "trajectory": tid,
                                        **{
                                            k: t.get(k)
                                            for k in (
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
                                            )
                                        },
                                    },
                                )
                    for key, m in rows.items():
                        m["reference"] = ref
                        assert m["status"] == "ok"
                        metrics = m["scores"][ref]
                        zeros += int(metrics["zero_denominator"])
                        ck = assets.get(m["model"], {})
                        header = {
                            **e,
                            "reference": ref,
                            "reference_sha256": record["target_sha256"][ref],
                            "checkpoint_sha256": ck.get("sha256"),
                            "training_seed": ck.get("training_seed"),
                            "state": ck.get("state_key"),
                            "alpha_c": 0.9 if m["conditioning"] == "spatial" else 0.0,
                            "prediction_path": (folder / "arrays.npz").as_posix(),
                            "archive_sha256": record["arrays_sha256"],
                        }
                        tables.emit(
                            "per-case",
                            {
                                **header,
                                **{k: v for k, v in m.items() if k != "scores"},
                                **{k: v for k, v in metrics.items() if k != "hdr"},
                            },
                        )
                        tables.emit(
                            "hdr-saturation",
                            {**case, "reference": ref, "method": key, **metrics["hdr"]},
                        )
                        small = dict(
                            parent=e["parent"],
                            spp=e["spp"],
                            total_s=m["total_s"],
                            **{k: v for k, v in metrics.items() if k in SUMMARY or k in COUNTS},
                            **{k: metrics["hdr"][k] for k in HDR},
                        )
                        for unit in scopes(e):
                            groups[e["split"], ref, key, *unit].append(small)
                        counts[e["split"], ref, key] += 1
                    for row, detail in pairs(rows, registry, ref, case):
                        tables.emit("paired", row)
                        if detail:
                            tables.emit("pooled-ablations", {**row, **detail})
                        for unit in scopes(e):
                            by_pair[e["split"], ref, row["contrast"], *unit].append(row)
                        logical += 1
                summaries(groups, tables)
                reduce_pairs(by_pair, tables, signs)
                print(stage, ref, len(entries), "verified", flush=True)
        for (split, label, scope, unit, spp), values in signs.items():
            assert set(values) == {"mean", "A", "B"}
            row = dict(split=split, contrast=label, scope=scope, unit=unit, spp=spp)
            for j, k in enumerate(("q", "rgb_rmse")):
                v = [values[ref][j] for ref in ("mean", "A", "B")]
                row.update({f"{k}_{ref}": val for ref, val in zip(("mean", "A", "B"), v)})
                row["sign_change_" + k] = bool(min(v) < 0 < max(v)) if None not in v else None
            tables.emit("reference-sensitivity", row)
    assert verified == observations * 3 * len(mset) == tables.count["per-case"]
    assert logical == observations * 3 * len(registry["pairs"]) == tables.count["paired"]
    tables.finish()
    write_json(out / "method-registry.json", registry)
    coverage = dict(
        observations=observations,
        method_count=len(mset),
        predictions=verified // 3,
        direct_rescores=verified,
        zero_denominators=zeros,
        contrasts=len(registry["pairs"]),
        rows=dict(tables.count),
        stages=stages,
        hashes={
            p.name: sha256(p)
            for p in [out / (n + ".csv") for n in tables.count] + [out / "method-registry.json"]
        },
        code=sha256(Path(__file__)),
    )
    write_json(out / "coverage.json", coverage)
    print(observations, len(mset), verified, logical, zeros)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        phase = sys.argv[1]
        assert phase.startswith("fixed-")
        report([phase], transfer(), REPORT / phase)
    else:
        report(["development", "audit"], read_json(REPORT / "selection.json")["registry"], REPORT)
