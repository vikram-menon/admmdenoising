"""Freeze only after the full audit replay, diagnostics, figures and verification have passed."""

import sys
import time
from collections import Counter
from pathlib import Path as P

import numpy as np

from admmdenoising.studies.bright_dark_errors.metrics import POLICY

from .data import (
    ART,
    AUDIT,
    CONFIG,
    DEV,
    E09_RECORDS,
    LOCK_SHA,
    PLAN,
    REFS,
    REP,
    ROOT,
    RUNFILE,
    SEEDS,
    SRC,
    TEST,
    V5,
    V6,
    V7,
    V8,
    C,
    check,
    checked,
    git,
    hashes,
    locked,
    metadata,
    now,
    read,
    rows,
    run,
    sha256,
    state,
    write,
)
from .gpu import design
from .infer import REG, STAGES, TOL, stage_of
from .select import choose, registry
from .stats import ENDPOINTS, contrasts

FILES = [
    RUNFILE,
    REG,
    CONFIG,
    REP / "split-history.json",
    REP / "dev-replay.csv.gz",
    REP / "dev-pool.csv",
    REP / "selection.json",
    REP / "tests.json",
    REP / TEST / "design.json",
    REP / AUDIT / "verification.json",
    REP / "analysis-plan.md",
    V5 / "reserved-manifest.json",
    V5 / "split-seeds.json",
    V5 / "checksums.csv",
    ROOT / "dataset.json",
    V6 / "method-registry.json",
    V6 / "lock.json",
    V7 / "execution-plan.json",
    V8 / "REPRODUCE.md",
    E09_RECORDS / "model-registry.json",
    E09_RECORDS / "checkpoint-index.json",
    P("configs/protocols/denoiser_transfer.json"),
    P("configs/protocols/rendering_cost.json"),
    P("configs/protocols/intermediate_training.json"),
    *SRC.rglob("*.py"),
    *P("scripts").glob("*e10*.py"),
    P("tests/studies/held_out_test/test_held_out_test.py"),
]


def document(t, methods, choice, design):
    """Describe the frozen cases, comparisons, selected pipeline and timing design."""
    lines = [
        "# E10 · Analysis plan before test access",
        "",
        f"Frozen {t} UTC. Run \u0060{C['run']}\u0060 on branch \u0060{git('branch', '--show-current')}\u0060. "
        "The [machine plan](analysis-plan.json) binds this file and the source tree to a [SHA-256](analysis-plan.sha256). "
        "This is a local, prospective analysis lock after an audit dry run. No external preregistration is claimed.",
        "",
        "## Scope and provenance",
        "",
        "The [E05 test manifest](../../E05/e05-20261211-v2/reserved-manifest.json) has SHA-256 "
        "\u0060"
        + sha256(V5 / "reserved-manifest.json")
        + "\u0060. Reconcile its 20 parents with all 90 frozen split assignments, "
        "per-parent manifest hashes, geometry, full-asset fingerprints, 22,960 used seeds and 810 ledger entries using metadata. "
        "The earlier studies used only authorized integrity and reference QA on test. Development alone determines the winner. "
        "Training is restricted to train-v2 for E09. Published and historical weights stay fixed. Shared scene templates limit external validity. "
        "The [dry run](audit-v2/verification.json) exercised all quality methods, reports and one interleaved media timing block. "
        "Audit scores are excluded from selection and inference on test.",
        "",
        "| Family | Test parents in stable order | First parent for replay |",
        "|---|---|---|",
    ]
    all_test = [e for e in run()["cases"] if e["split"] == TEST]
    for family in sorted({e["family"] for e in all_test}):
        pp = sorted({e["parent"] for e in all_test if e["family"] == family})
        assert pp[0] in design["config"]["parents"]
        lines.append(f"| {family} | " + ", ".join(pp) + f" | {pp[0]} |")
    lines += [
        "",
        "Each parent contributes a 256 × 256 view, with three independent seeds at 8 spp and three at 32. "
        "Each input and both references must match the E05 hashes before use. The test reader requires the verified lock. "
        "No target, oracle or derived mask may reach inference. Raw RGB, the original low-sample stacks and each allowed guide are fixed across a pair. "
        "No retuning, altered thresholds, replacement parents, selective reruns or checkpoint choice.",
        "",
        "## Fixed methods",
        "",
        "Use the [38 concrete IDs](method-registry.json), including the direct call, scalar and firefly K8 for frozen FFDNet "
        "(uniform σ = 10/255, ρ = 0.75) and guided OIDN (ρ = 0.5), raw, DRUNet, BM3D, guided OptiX and historical spatial 1k once, "
        "plus the historical spatial scalar and pooled K8 pair (σ = 15/255, ρ = 0.125). "
        "All spatial W use αW = 0.9. Spatial C is the fixed positive firefly setting with αC = 0.9. "
        "The four E09 groups use their [12 paired models](../../E09/e09-20261212-paired/model-registry.json) at 1,000 updates, "
        "seeds 62026, 62027 and 62028, σ = 15/255, direct and historical K8 firefly at ρ = 1. "
        "The trained scalar ρ = 1 identity control was verified on development. E10 has no additional trained scalar or non-unit arm.",
        "",
        "The [eight-candidate pool](dev-pool.csv) is four E06 short firefly aliases and four E09 firefly groups. "
        "Recompute mean-reference q on all 60 development cases from the archived arrays. Minimize the equally weighted parent mean, averaging paired seeds first. "
        "Ties within 10⁻⁷ favor fewer calls, then comparable lower cost and stable ID. The selected loop is \u0060"
        + choice["winner"]
        + "\u0060 (guided OIDN K3, ρ = 0.25). It adds one distinct output to 37. Expected coverage is 4,560 arrays, 13,680 scores and 19,800 trace rows. "
        "Each ADMM trajectory reuses the exact direct first call for quality where possible. No timed prefix reuse.",
        "",
        "## Decisions",
        "",
        "Use the float64 pixelwise A/B mean for the primary, then repeat against A and B with independent denominators and masks. "
        "e is the square root of mean squared linear RGB error across all channels and pixels. q = e / e(raw). "
        "Flag zero denominators and retain absolute errors, using only common nonzero q pairs. An empty parent/spp makes the q decision incomplete. "
        "Average paired training scores, render seeds within spp, both spp within parent and then parents equally. "
        "Never average predictions. Report candidate minus baseline, percentage gain 100 × (1 − mean candidate / mean baseline), parent W/T/L at 10⁻⁷, "
        "worst parent and descriptive 8/32 spp and family effects. Rebuild both means in each of 10,000 paired draws of 20 parents with replacement "
        "using NumPy PCG64 seed 74010 in stable order. Use the 2.5th and 97.5th percentiles.",
        "",
        "| Slot | Candidate | Baseline |",
        "|---|---|---|",
    ]
    pairs = contrasts(choice["winner"])
    for k in ("primary", *"abcdef"):
        if k == "e":
            lines.append("| e | Deferred budget search | Adjustment p = 1 only |")
        else:
            lines.append(f"| {k} | \u0060{pairs[k][0]}\u0060 | \u0060{pairs[k][1]}\u0060 |")
    lines += [
        "",
        "A combined-spp primary Δq interval wholly below zero supports a gain. An interval including zero leaves uncertainty. "
        "No equivalence margin. Exact two-sided sign-flip tests use all 2²⁰ paired parent sign patterns under exchangeability, including equality. "
        "Use α = 0.05. Keep the primary separate. Apply Holm over a–f for combined mean-reference q, using p = 1 only for adjustment for deferred or incomplete slots. "
        "Other contrasts, training seeds, both individual references, regions, individual spp, absolute RMSE and timing are descriptive.",
        "",
        "## Artifact and visual checks",
        "",
        "Use the unchanged [E08 array scorer](../../../../src/admmdenoising/studies/bright_dark_errors/metrics.py) and [definitions](../../E08/e08-20261212-audit/REPRODUCE.md#scoring-contract). "
        "The luminance tolerance is max(0.02, 0.5 × target luminance). Equality is acceptable. For each sign show output total = persistent + new and integrated excess. "
        "Average counts over seeds before summing observations. Use signed dim bias and RMSE on the bottom quartile and highlight MAE in the top percentile. "
        "Report losses among initially acceptable highlights. Rebuild masks for all three references. "
        "Plot the frozen parent differences and a forest of the fixed contrasts. For frozen, OIDN, historical spatial and f, show lowest and highest parent Δq, "
        "the most directional case in each and a 64² crop at maximum absolute change in squared luminance error. "
        "For f choose one location from seed-averaged loss differences and display all fits separately. Display uses unit-exposure Reinhard then sRGB.",
        "",
        "## Timing and fallback",
        "",
        "Use the [precomputed timing design](test-v2/design.json) with the [E07 measurement implementation](../../../../src/admmdenoising/studies/rendering_cost/worker.py) "
        "on one Colab T4 with the verified OIDN and OptiX libraries. Within each parent, warm every method and render seed. "
        "Independently shuffle all 18 combinations in each of three rounds, PCG64 seed 74010. Measure synchronized rendering through host output. "
        "The six pipelines are native raw 32, frozen once, frozen K8 scalar and firefly, guided OIDN once and guided OptiX once, all denoised at 8 spp. "
        "Use E05 individual draws for the K8 pair and disjoint native draws starting at 23,000,000 for batched pipelines. Score each first timed output in ordinary RGB RMSE. "
        "Compare actual first calls on the shared stack separately. Report medians over repetitions then seeds for time, means over seeds for error and paired parent intervals. "
        "Each parent’s own repeated raw time is its budget. Time above it is a miss. A joint miss exceeds either that time or raw error. "
        "Report all three raw rounds and third-minus-first drift. No cross-host pooling, K2 replay, E07-CPU settings or replacement for e.",
        "",
        "Complete the primary and guided OIDN contrasts first, direct controls, all paired E09 fits and remaining locked comparisons. "
        "Work on separate devices may overlap. The descriptive replay is the first cut on a projected overrun. No exclusions or unavailable arms at lock. "
        "Preserve failures and complete paired subsets, with no imputation. If primary coverage fails after opening, report it as incomplete. "
        "Stop launching work by 21:41:20 UTC and finish closeout by 22:01:20 UTC. Release and verify absence of the assigned T4 after the GPU exports. "
        "Subsequent extensions on viewed parents are exploratory. Confirmation of a new claim requires fresh independent parents.",
    ]
    path = REP / "analysis-plan.md"
    assert not path.exists()
    path.write_bytes(("\n".join(lines) + "\n").encode("utf8"))


def gates():
    """Require a clean test boundary and successful audit checks before locking."""
    assert not PLAN.exists() and not LOCK_SHA.exists() and not (ART / TEST).exists()
    # Only the timing design may predate the lock. Existing test outputs would compromise the
    # separation between selection and evaluation.
    assert {p.name for p in (REP / TEST).iterdir()} == {"design.json"}
    r = run()
    checked(r["sources"])
    checked(r["provenance"])
    checked(r["dependencies"])
    assert metadata() == r["cases"]
    prior = read(REP / "split-history.json")
    assert (
        prior["prior_test_rows"] == 0
        and prior["distinct_eval_parents"] == 30
        and len(prior["checked"]) == 12
    )
    checked({p: record["sha256"] for p, record in prior["checked"].items()})
    assert r["revision"] == git("rev-parse", "HEAD")
    audit = REP / AUDIT
    receipt = read(audit / "verification.json")
    checked(receipt["artifacts"])
    assert all(
        (audit / n).exists()
        for n in ("TABLES.md", "REPLAY.md", "forest.png", "parents.png", "crops-primary.png")
    )
    checked(read(REP / "tests.json")["sources"])
    verified = read(REP / "tests.json")
    analysis = read(audit / "analysis.json")
    sel = read(REP / "selection.json")
    checked(sel["sources"])
    winner = sel["winner"]
    declared = read(REG)
    assert declared == registry(winner)
    assert (
        sel["complete"]
        and sel["split"] == DEV
        and len(sel["pool"]) == 8
        and choose(sel["pool"]) == winner
    )
    assert {x["id"] for x in sel["pool"]} == set(
        C["dev_aliases"] + [g + "/firefly" for g in C["groups"]]
    )
    assert winner == "e02/oidn/short/firefly" and not any(x["uses_reference"] for x in declared)
    tests = read(E09_RECORDS / "coverage.json")
    checks = read(audit / "coverage.json")
    hw = read(audit / "hardware.json")
    session = read(REP / "session.json")
    v7 = read(V7 / "execution-plan.json")
    timing = design(TEST)
    assert timing == read(REP / TEST / "design.json")
    early = read(audit / "pilot-forecast.json")
    assert receipt["stats"]["paired"] == analysis["rows"]["paired.csv.gz"]
    assert set(receipt["stats"]["exact"]) == set(ENDPOINTS) and analysis["slots"] == 6
    # Use measured times rather than expectations from earlier runs. Count verifying and reporting time twice.
    local = {s: read(audit / (s + "-complete.json"))["compute_s"] for s in STAGES}
    score = sum(read(audit / (s + "-scored.json"))["elapsed_s"] for s in (*STAGES, "optix"))
    verification = receipt["seconds"]
    clocks = state()
    min_primary = 2 * (local["core"] + score + verification) + 300
    min_quality = 1.5 * (sum(local.values()) + score + verification) + 600
    min_with_timing = min_quality + early["seconds"] * 10 + 300
    forecast = dict(
        local_s=local,
        scoring_s=score,
        audit_recheck_s=verification,
        protected_primary_s=min_primary,
        quality_allowance_s=min_quality,
        with_timing_s=min_with_timing,
        **clocks,
    )
    gate = dict(
        pinned_E05_metadata=checks["cases"] == 120 and len({e["parent"] for e in r["cases"]}) == 90,
        split_history=read(E09_RECORDS / "corpus.json")["split"] == "train-v2"
        and read(V6 / "lock.json")["selection_split"] == DEV,
        development_only=sel["predictions_recomputed_from_archives"] == 960 and sel["complete"],
        E09_paired=tests["verified_models"] == 12
        and tests["identity_checks"] == 720
        and tests["missing"] == 0
        and len({m["model_sha256"] for m in declared if m.get("model_sha256")}) == 12,
        audit_verified=receipt["passed"]
        and receipt["score_replays"] == 13680
        and checks["verified"] == 4560
        and checks["missing"] == checks["raw_zero"] == checks["failed"] == 0,
        references_excluded=checks["same_mask_groups"] == 360
        and all(m["uses_reference"] is False for m in declared),
        guides_and_controls=all(
            read(audit / (s + "-complete.json"))["comparisons"]
            == 120 * sum(stage_of(m) == s for m in declared)
            for s in ("core", "direct", "remaining")
        )
        and len(read(audit / "optix-complete.json")["audit_rms"]) == 120,
        reporting=receipt["stats"]["independent_intervals"] == 2 * analysis["rows"]["effects.csv"]
        and checks["output_total_checks"] == 27360,
        tests=verified["passed"] >= 122 and verified["skipped"] == 0,
        # E07's hardware snapshot predates its documented high-spp relock. Require the final timed worker.
        hardware="T4" in hw["gpu"]
        and not session.get("released")
        and hw["source"] == v7["worker_sha256"]
        and all(
            hw[k] == v7["hardware"][k]
            for k in ("oidn", "optix", "tf32", "variant", "torch_threads")
        )
        and receipt["timing"]["timed_runs"] == 54,
        disk=clocks["free_bytes"] > 10e9,
        primary_ready=clocks["remaining_work_s"] > min_primary
        and checks["per_method"]["frozen-s10-firefly-r0.75-a0.9-k8"] == 120,
    )
    assert all(gate.values()), gate
    return r, receipt, sel, declared, timing, forecast, gate


def freeze():
    """Publish the analysis plan and verify its digest through the test reader."""
    r, receipt, sel, methods, timing, forecast, gate = gates()
    assert forecast["remaining_work_s"] > forecast["with_timing_s"], (
        "Check the fallback forecast before opening"
    )
    t = now()
    document(t, methods, sel, timing)
    plan = dict(
        utc=t,
        run_sha256=sha256(RUNFILE),
        revision=r["revision"],
        config=C,
        all_gates_passed=True,
        gates=gate,
        forecast=forecast,
        audit_sha256=sha256(REP / AUDIT / "verification.json"),
        frozen_files=hashes(FILES),
        audit_coverage=read(REP / AUDIT / "coverage.json"),
        diagnostic_policy=POLICY,
        test_cases=[e for e in r["cases"] if e["split"] == TEST],
        methods=methods,
        available=38,
        unavailable=[],
        timing_design=sha256(REP / TEST / "design.json"),
        timing_subset=timing["config"]["parents"],
        selected=sel["winner"],
        selection_pool=sel["pool"],
        expected=dict(predictions=4560, scores=13680, trace_rows=19800, timed=540),
        primary="Mean-reference frozen firefly minus scalar q. Support if combined 95% interval strictly negative.",
        endpoints=list(ENDPOINTS),
        comparisons=contrasts(sel["winner"]),
        holm=list("abcdef"),
        deferred=["e"],
        reference="float64 image mean of A and B, repeat with A and B separately. Rebuild masks and raw denominator.",
        assets=r["dependencies"],
        hardware=read(REP / AUDIT / "hardware.json"),
        quality_tolerances=TOL,
        first_call="exact raw first step, common input/first call shared within local trajectories",
        exclusions=[],
        missing="No imputation or replacement. Incomplete formal contrast excluded and p=1 only for secondary adjustment. Preserve all failures.",
        figures=[
            "forest",
            "parent-spp",
            "frozen/OIDN/spatial and all-seed f best/worst crops",
            "budget",
        ],
        unsealing="Only after this plan and its digest are persisted. No earlier loader access.",
    )
    h = write(PLAN, plan)
    with LOCK_SHA.open("xb") as f:
        f.write((h + "  analysis-plan.json\n").encode())
    assert locked() == h
    print(t, h, gate, forecast)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(gates()[-2:])
    elif sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "verify":
        print(locked())
