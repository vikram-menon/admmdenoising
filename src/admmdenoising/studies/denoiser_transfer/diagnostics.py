"""Read the E06 ledger for fixed-budget diagnostics, timings and support checks."""

from collections import Counter, defaultdict
from statistics import fmean

from .match import rows_for
from .plan import AUDIT, CFG, DEV, REPORT, read_json, save_csv, verify_lock
from .verify import read

TIMES = (
    "denoiser_s",
    "inference_s",
    "conditioning_s",
    "weight_s",
    "dominance_s",
    "variance_s",
    "pooled_s",
    "pooled_scale_s",
    "flat_s",
    "flat_scale_s",
    "preprocessing_s",
    "total_s",
    "setup_s",
    "warmup_s",
)
TRACK = (
    "negative",
    "above_white",
    "clipped",
    "primal_rms",
    "dual_rms",
    "x_change_rms",
    "z_change_rms",
    "u_change_rms",
)


def resources(lock):
    """Times are per logical prediction. Keep model setup and per-case setup separate."""
    plan = read_json(REPORT / "plan.json")
    reg = read_json(REPORT / "method-registry.json")
    caps = {r["model"]: r for r in read(REPORT / "support.csv")}
    aliases = defaultdict(list)
    for tag, k in reg["aliases"].items():
        if (
            tag.startswith(("matched/", "fixed/", "optimized/", "guides/", "alone/"))
            or tag.endswith(("/single", "/cap", "/cap-only", "/gmon"))
            or tag == "raw"
        ):
            aliases[k].append(tag)
    for split, stage in ((DEV, "matched"), (AUDIT, "locked")):
        for m in [*lock["supported"], "none"]:
            columns = defaultdict(lambda: defaultdict(list))
            peaks = []
            for e, rec, _ in rows_for(m, stage):
                if "peak_bytes" in rec:
                    peaks.append(rec["peak_bytes"])
                for r in rec["results"]:
                    k = r["method"]
                    group = columns[k]
                    trace = rec["traces"][r["trajectory_id"]][: r["step"]]
                    assert len(trace) == r["step"]
                    for key in TIMES:
                        if r.get(key) is not None:
                            group[key].append(r[key])
                    for key in TRACK:
                        group[key].extend(t[key] for t in trace if t.get(key) is not None)
                    if trace and "primal_rms" in trace[-1]:
                        group["last_primal"].append(trace[-1]["primal_rms"])
                    group["cost_source"].append(r.get("source_run", "E06"))
            for job in reg["methods"]:
                if job["model"] != m:
                    continue
                k = job["method"]
                group = columns[k]
                n = len(group["cost_source"])
                assert n == CFG["splits"][split]
                result = dict(
                    split=split,
                    model=m,
                    method=k,
                    roles="|".join(aliases[k]),
                    calls=job["step"],
                    n=n,
                    errors=0,
                    device=caps[m if m != "none" else "raw"]["engine"],
                    pilot_model_setup_s=plan["estimates"].get(m, {}).get("setup_s"),
                    local_process_peak_bytes=max(peaks, default=None),
                    cost_source="|".join(sorted(set(group["cost_source"]))),
                )
                for key in (*TIMES, *TRACK, "last_primal"):
                    result["mean_" + key] = fmean(group[key]) if group[key] else None
                for key in TRACK:
                    result["max_" + key] = max(group[key], default=None)
                yield result


def diagnostics():
    """Check timing, paired outcomes and support for each denoiser comparison."""
    lock = verify_lock()
    save_csv(REPORT / "resources.csv", resources(lock))
    results = []
    for r in read(REPORT / "effects.csv"):
        if r["reference"] != "mean" or r["split"] != AUDIT or r["spp"] != "0":
            continue
        if r["kind"] in ("matched", "fixed") and r["contrast"].endswith(
            (
                "/weighting",
                "/iteration",
                "/net",
                "/guided-once",
                "/pooled-shuffle",
                "/pooled-flat",
                "/pooled-firefly",
            )
        ):
            results.append(
                {
                    k: r[k]
                    for k in [
                        "contrast",
                        "model",
                        "k",
                        "rho",
                        "primary",
                        "wins",
                        "ties",
                        "losses",
                        "parent_wins",
                        "parent_ties",
                        "parent_losses",
                        "reference_changes",
                        "quality",
                        *[
                            a + b
                            for b in ("q", "rgb_rmse", "dim_rmse", "highlight_rmse")
                            for a in (
                                "candidate_",
                                "baseline_",
                                "delta_",
                                "lo_delta_",
                                "hi_delta_",
                                "gain_",
                                "lo_gain_",
                                "hi_gain_",
                            )
                        ],
                        *[
                            a + b
                            for b in (
                                "dim_bias",
                                "highlight_bias",
                                "lost_highlights",
                                "output_over_n",
                            )
                            for a in ("candidate_", "baseline_", "delta_")
                        ],
                    ]
                }
            )
    save_csv(REPORT / "tradeoffs.csv", results)
    # Count sign changes and adverse examples on the same individual inputs.
    counts = defaultdict(Counter)
    for r in read(REPORT / "paired.csv.gz"):
        if r["reference"] != "mean" or r["split"] != AUDIT or r["kind"] not in ("fixed", "matched"):
            continue
        c = counts[r["contrast"]]
        c["n"] += 1
        for key in (
            "q",
            "rgb_rmse",
            "dim_rmse",
            "highlight_rmse",
            "dim_bias",
            "highlight_bias",
            "lost_highlights",
            "output_over_n",
        ):
            delta = float(r["delta_" + key])
            c["higher_" + key] += int(delta > 0)
            c["sign_changes_" + key] += int(key in r["reference_changes"].split("|"))
            # Signed bias can increase as it approaches zero. Count increases in magnitude
            # separately to distinguish a larger error from a change of direction.
            if key.endswith("_bias"):
                c["larger_abs_" + key] += int(
                    abs(float(r["candidate_" + key])) > abs(float(r["baseline_" + key]))
                )
    assert all(c["n"] == 120 for c in counts.values())
    save_csv(REPORT / "individual-failures.csv", (dict(contrast=k, **v) for k, v in counts.items()))
    print("Resource and adverse-outcome tables verified", len(counts), len(results))


if __name__ == "__main__":
    diagnostics()
