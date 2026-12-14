"""Seal E02 schedules from development scores before any legacy replay."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.studies.pilot_checkpoints.report import average

from .run import CONDITIONING, Trajectory, paths, saved_record, smoke_jobs


def collect(artifact, report, run, stage):
    """Gather completed records for E02 select."""
    if stage in ("smoke", "smoke-replay", "grid"):
        split = "development"
        schedule_hash = run["config_sha256"]
        jobs = run["grid"] if stage == "grid" else smoke_jobs(run["e02_config"], run["grid"])
    else:
        schedule_path = report / f"schedule-{stage}.json"
        schedule = read_json(schedule_path)
        split, jobs, schedule_hash = schedule["split"], schedule["jobs"], sha256(schedule_path)
    groups = defaultdict(list)
    for job in jobs:
        groups[Trajectory(**job["trajectory"]).group].append(job)
    selected = [entry for entry in run["cases"] if entry["split"] == split]
    if stage in ("smoke", "smoke-replay"):
        selected = [e for e in selected if e["case"] == run["e02_config"]["smoke_case"]]
    for entry in selected:
        for group, requests in groups.items():
            folder = artifact / stage / entry["case"] / group
            provenance = {
                "stage": stage,
                "case": entry["case"],
                "input_sha256": entry["input_sha256"],
                "schedule_sha256": schedule_hash,
                "jobs": requests,
            }
            yield entry, folder, requests, saved_record(folder, provenance)


def aggregate_grid(groups, state, grid_rows):
    """Process aggregate grid for E02 select using Trajectory."""
    for entry, folder, requests, saved in groups:
        if not saved:
            raise ValueError(f"Finish the declared development schedule before selecting: {folder}")
        for request in requests:
            job = Trajectory(**request["trajectory"])
            result = saved["results"][job.key]
            for step in request["steps"]:
                key = (job, step)
                state[key] += 1
                if result["status"] != "ok":
                    continue
                score = result["scores"][str(step)]
                grid_rows[key].append(
                    {
                        "parent_scene": entry["parent_scene"],
                        "spp": entry["spp"],
                        "q": score["metrics"]["A"]["q"],
                        "rgb_rmse": score["metrics"]["A"]["rgb_rmse"],
                        "seconds": score["denoiser_seconds"],
                    }
                )


def grid_summary(artifact, report, run, stages):
    """Return grid summary for E02 select using aggregate_grid, collect."""
    state, rows = defaultdict(int), defaultdict(list)
    for stage in stages:
        aggregate_grid(collect(artifact, report, run, stage), state, rows)
    expected = sum(e["split"] == "development" for e in run["cases"])
    summary = []
    for (job, step), count in state.items():
        values = rows[job, step]
        if count != expected:
            raise ValueError(f"Unexpected coverage for {job.key}, K={step}: {count}/{expected}")
        summary.append(
            {
                "method": job.key,
                **asdict(job),
                "step": step,
                "expected": expected,
                "n": len(values),
                "n_q": sum(row["q"] is not None for row in values),
                "mean_q": average(values, "q"),
                "mean_rgb_rmse": average(values, "rgb_rmse"),
                "mean_denoiser_seconds": average(values, "seconds"),
            }
        )
    return summary


def winner(pool, tie):
    """Return winner for E02 select."""
    eligible = [r for r in pool if r["n_q"] == r["expected"]]
    if not eligible:
        raise ValueError("No development candidate has full paired q coverage")
    best = min(r["mean_q"] for r in eligible)
    tied = [r for r in eligible if r["mean_q"] - best <= tie]
    return min(tied, key=lambda r: (r["step"], r["mean_denoiser_seconds"], r["method"]))


def shortest_within(rows, best, limit, tie):
    """Return shortest within for E02 select using winner."""
    eligible = [
        r for r in rows if r["n_q"] == r["expected"] and r["mean_q"] <= best["mean_q"] * (1 + limit)
    ]
    shortest = min(r["step"] for r in eligible)
    return winner([r for r in eligible if r["step"] == shortest], tie)


def lanes(run):
    """Yield lanes for E02 select."""
    axes = run["e02_config"]
    for model in CONDITIONING:
        sigmas = None if model in ("frozen", "oidn") else [axes["trained_sigma"]]
        yield model, "main", sigmas
        if model.startswith("1k-"):
            for sigma in axes["trained_sensitivity"]:
                yield model, f"sigma-{sigma}", [sigma]


def by_lane(run, rows):
    """Yield by lane for E02 select using lanes."""
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    for model, lane, sigmas in lanes(run):
        yield (
            model,
            lane,
            [row for row in by_model[model] if sigmas is None or row["sigma_255"] in sigmas],
        )


def descriptor(row):
    """Return trajectory, step, method, development_mean_q, development_mean_rgb_rmse for E02 select."""
    job = Trajectory(row["model"], row["sigma_255"], row["solver"], row["rho"], row["alpha"])
    return {
        "trajectory": asdict(job),
        "step": row["step"],
        "method": job.key,
        "development_mean_q": row["mean_q"],
        "development_mean_rgb_rmse": row["mean_rgb_rmse"],
    }


class Jobs:
    def __init__(self):
        """Initialize Jobs."""
        self.steps = defaultdict(set)
        self.save = defaultdict(set)

    def add(self, job, steps, *, save=False):
        """Append an entry for E02 select."""
        self.steps[job].update(steps)
        if save:
            self.save[job].update(steps)

    def add_pick(self, pick, *, save=False):
        """Add pick for E02 select."""
        self.add(Trajectory(**pick["trajectory"]), [pick["step"]], save=save)

    def registry(self):
        """Assemble the method registry for E02 select."""
        ordered = sorted(self.steps, key=lambda job: (job.group, job.solver != "single", job.key))
        return [
            {
                "trajectory": asdict(job),
                "steps": sorted(self.steps[job]),
                "save_steps": sorted(self.save[job]),
            }
            for job in ordered
        ]


def boundary_jobs(run, rows):
    """Return jobs, triggers for E02 select."""
    axes = run["e02_config"]
    low, high = min(axes["centers"]), max(axes["centers"])
    tie = run["config"]["paired_tie_atol"]
    jobs, triggers = Jobs(), []
    for model, lane, values in by_lane(run, rows):
        for step in axes["steps"][1:]:
            for solver in ("scalar", "firefly"):
                best = winner(
                    [row for row in values if row["step"] == step and row["solver"] == solver], tie
                )
                if best["rho"] not in (low, high):
                    continue
                rho = low / 2 if best["rho"] == low else high * 2
                triggers.append(
                    {"model": model, "lane": lane, "trigger": descriptor(best), "tested_rho": rho}
                )
                for solver, alpha in (("scalar", 0.0), ("firefly", 0.9)):
                    jobs.add(
                        Trajectory(model, best["sigma_255"], solver, rho, alpha), axes["steps"][1:]
                    )
    return jobs, triggers


def pick_by_k(run, rows):
    """Return pick by k for E02 select using by_lane, winner."""
    axes = run["e02_config"]
    tie = run["config"]["paired_tie_atol"]
    choices = {}
    for model, lane, values in by_lane(run, rows):
        scalar, diagonal = {}, {}
        lookup = {(r["sigma_255"], r["solver"], r["rho"], r["alpha"], r["step"]): r for r in values}
        per_k = {}
        for step in axes["steps"][1:]:
            scalar[step] = winner(
                [r for r in values if r["step"] == step and r["solver"] == "scalar"], tie
            )
            diagonal[step] = winner(
                [r for r in values if r["step"] == step and r["solver"] == "firefly"], tie
            )
            r = scalar[step]
            matched = lookup[(r["sigma_255"], "firefly", r["rho"], 0.9, step)]
            per_k[str(step)] = {
                "scalar": descriptor(r),
                "matched_firefly": descriptor(matched),
                "independent_firefly": descriptor(diagonal[step]),
            }
        single = winner([r for r in values if r["step"] == 1], tie)
        pools = {"scalar": list(scalar.values()), "firefly": list(diagonal.values())}
        iterations = {
            solver: {
                "best": descriptor(best),
                "short": descriptor(
                    shortest_within(pool, best, axes["near_minimum_fraction"], tie)
                ),
            }
            for solver, pool in pools.items()
            for best in [winner(pool, tie)]
        }
        iterative = winner(pools["scalar"] + pools["firefly"], tie)
        all_steps = [single, *pools["scalar"], *pools["firefly"]]
        overall = winner(all_steps, tie)
        choices[f"{model}/{lane}"] = {
            "model": model,
            "lane": lane,
            "per_k": per_k,
            "one_pass": descriptor(single),
            "loops": iterations,
            "best_iterative": descriptor(iterative),
            "best_including_one_pass": descriptor(overall),
            "short_including_one_pass": descriptor(
                shortest_within(all_steps, overall, axes["near_minimum_fraction"], tie)
            ),
        }
    return choices


def strength_jobs(run, choices):
    """Return strength jobs for E02 select using Trajectory."""
    jobs = Jobs()
    for lane in choices.values():
        for entry in lane["per_k"].values():
            scalar = entry["scalar"]
            job = Trajectory(**scalar["trajectory"])
            for alpha in run["e02_config"]["strength_sensitivity"]:
                jobs.add(
                    Trajectory(job.model, job.sigma_255, "firefly", job.rho, alpha),
                    [scalar["step"]],
                )
    return jobs


def replay_jobs(run, choices, strengths):
    """Return jobs, contrasts, curves for E02 select."""
    jobs, contrasts, curves = Jobs(), [], []
    steps = run["e02_config"]["steps"]
    tie = run["config"]["paired_tie_atol"]

    def pick(job, step, save=False):
        """Return trajectory, step, method for E02 select."""
        jobs.add(job, [step], save=save)
        return {"trajectory": asdict(job), "step": step, "method": job.key}

    def pair(lane, label, candidate, baseline):
        """Process pair for E02 select."""
        contrasts.append(
            {"lane": lane, "contrast": label, "candidate": candidate, "baseline": baseline}
        )

    def fixed_curve(lane, label, job):
        """Process fixed curve for E02 select using Trajectory."""
        single = Trajectory(job.model, job.sigma_255, "single")
        points = [pick(single, 1), *[pick(job, step) for step in steps[1:]]]
        curves.extend({"lane": lane, "curve": label, **p} for p in points)

    for lane, choices_for_model in choices.items():
        model = choices_for_model["model"]
        main = choices_for_model["lane"] == "main"
        direct = choices_for_model["one_pass"]
        jobs.add_pick(direct, save=main)
        for label in ("scalar", "matched_firefly", "independent_firefly"):
            curves.append({"lane": lane, "curve": f"tuned-{label}", **direct})
        for k, trio in choices_for_model["per_k"].items():
            for label, p in trio.items():
                jobs.add_pick(p)
                curves.append({"lane": lane, "curve": f"tuned-{label}", **p})
            pair(lane, f"matched-penalty-k{k}", trio["matched_firefly"], trio["scalar"])
            pair(lane, f"independent-penalty-k{k}", trio["independent_firefly"], trio["scalar"])
            for label, p in trio.items():
                job = Trajectory(**p["trajectory"])
                pick(Trajectory(model, job.sigma_255, "single"), 1)
                if main:
                    repeated = pick(Trajectory(model, job.sigma_255, "repeat"), int(k))
                    pair(lane, f"repeat-vs-{label}-k{k}", repeated, p)
                    if job.solver == "firefly":
                        blend = pick(Trajectory(model, job.sigma_255, "blend", job.rho, 0.9), 1)
                        pair(lane, f"blend-vs-{label}-k{k}", blend, p)
            scalar = trio["scalar"]
            r = Trajectory(**scalar["trajectory"])
            for alpha in run["e02_config"]["strength_sensitivity"]:
                p = pick(Trajectory(model, r.sigma_255, "firefly", r.rho, alpha), int(k))
                pair(lane, f"strength-{alpha:g}-k{k}", p, scalar)
        for label in ("best_iterative", "best_including_one_pass", "short_including_one_pass"):
            p = choices_for_model[label]
            jobs.add_pick(p, save=main)
            pair(lane, f"{label}-vs-one-pass", p, direct)
            if label == "best_iterative":
                job = Trajectory(**p["trajectory"])
                same_sigma = pick(Trajectory(model, job.sigma_255, "single"), 1)
                pair(lane, "best_iterative-vs-same-conditioning-one-pass", p, same_sigma)
        for solver, loops in choices_for_model["loops"].items():
            fixed_curve(lane, f"fixed-best-{solver}", Trajectory(**loops["best"]["trajectory"]))
            for label, p in loops.items():
                jobs.add_pick(p, save=main)
                pair(lane, f"{label}-{solver}-vs-one-pass", p, direct)
                if solver == "scalar":
                    r = Trajectory(**p["trajectory"])
                    matched = pick(
                        Trajectory(model, r.sigma_255, "firefly", r.rho, 0.9), p["step"], save=main
                    )
                    pair(lane, f"{label}-matched-vs-one-pass", matched, direct)
                    if label == "best":
                        fixed_curve(
                            lane, "fixed-matched-firefly", Trajectory(**matched["trajectory"])
                        )
                if main:
                    r = Trajectory(**p["trajectory"])
                    repeated = pick(Trajectory(model, r.sigma_255, "repeat"), p["step"], save=True)
                    pair(lane, f"{label}-{solver}-vs-repeat", p, repeated)
        if main:
            r = run["settings"]["oidn_rho"] if model == "oidn" else run["settings"]["ffdnet"]["rho"]
            sigma = None if model == "oidn" else run["settings"]["ffdnet"]["sigma_255"]
            historic = {
                "single": pick(Trajectory(model, sigma, "single"), 1, save=True),
                "scalar": pick(Trajectory(model, sigma, "scalar", r, 0.0), 8, save=True),
                "firefly": pick(Trajectory(model, sigma, "firefly", r, 0.9), 8, save=True),
                "repeat": pick(Trajectory(model, sigma, "repeat"), 8, save=True),
                "blend": pick(Trajectory(model, sigma, "blend", r, 0.9), 1, save=True),
            }
            for label in ("scalar", "firefly"):
                fixed_curve(
                    lane, f"fixed-historical-{label}", Trajectory(**historic[label]["trajectory"])
                )
                pair(lane, f"historical-{label}-vs-one-pass", historic[label], historic["single"])
            pair(lane, "historical-penalty", historic["firefly"], historic["scalar"])
            pair(lane, "historical-firefly-vs-blend", historic["firefly"], historic["blend"])
            candidates = [
                r
                for r in strengths
                if r["model"] == model and (model in ("frozen", "oidn") or r["sigma_255"] == sigma)
            ]
            if candidates:
                best = descriptor(winner(candidates, tie))
                choices_for_model["best_weaker_strength"] = best
                jobs.add_pick(best, save=True)
                pair(lane, "best-weaker-strength-vs-one-pass", best, direct)
    oidn_once = choices["oidn/main"]["one_pass"]
    for lane, choice in choices.items():
        if choice["lane"] == "main" and choice["model"] != "oidn":
            pair(
                lane,
                "best-including-one-pass-vs-oidn-once",
                choice["best_including_one_pass"],
                oidn_once,
            )
    return jobs, contrasts, curves


def development_replay(jobs, available):
    """Return development replay for E02 select."""
    existing = {(r["method"], r["step"]) for r in available if r["n"] == r["expected"]}
    pending = Jobs()
    for job, steps in jobs.steps.items():
        saved = jobs.save[job]
        if saved:
            pending.add(job, saved, save=True)
        new = {step for step in steps - saved if (job.key, step) not in existing}
        if new:
            pending.add(job, new)
    return pending


def schedule(report, stage, split, jobs, extra=None):
    """Order the pending jobs for E02 select."""
    job_list = jobs.registry()
    path = report / f"schedule-{stage}.json"
    manifest = read_json(report / "run.json")
    observations = sum(entry["split"] == split for entry in manifest["cases"])
    value = {
        "run_sha256": sha256(report / "run.json"),
        "split": split,
        "jobs": job_list,
        "expected_cells": observations * sum(len(j["steps"]) for j in job_list),
        **(extra or {}),
    }
    write_once(path, value)


def write_once(path, value):
    """Write once for E02 select."""
    if path.exists() and read_json(path) != value:
        raise ValueError(f"A different plan is already sealed at {path}")
    if not path.exists():
        write_json(path, value)


def main():
    """Run the E02 select workflow from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--plan", choices=("boundary", "strength", "replay"), required=True)
    args = parser.parse_args()
    artifact, report = paths(args.run_id)
    run = read_json(report / "run.json")
    stages = ["grid"]
    if args.plan != "boundary":
        stages.append("boundary")
    rows = grid_summary(artifact, report, run, stages)
    if args.plan == "boundary":
        jobs, triggers = boundary_jobs(run, rows)
        schedule(report, "boundary", "development", jobs, {"triggers": triggers})
    else:
        choices = pick_by_k(run, rows)
        if args.plan == "strength":
            schedule(report, "strength", "development", strength_jobs(run, choices))
        else:
            strengths = grid_summary(artifact, report, run, ["strength"])
            jobs, contrasts, curves = replay_jobs(run, choices, strengths)
            plan = {
                "run_sha256": sha256(report / "run.json"),
                "split": "development",
                "reference": "A",
                "selection_source_sha256": sha256(Path(__file__)),
                "rule": "Mean q, equal weight by parent and spp. Ties within 1e-7 use fewer calls, "
                "then measured prefix adapter time and stable ID.",
                "separate_trained_sigma_sensitivity": True,
                "boundary_evidence": sha256(report / "schedule-boundary.json"),
                "strength_evidence": sha256(report / "schedule-strength.json"),
                "choices": choices,
                "contrasts": contrasts,
                "curves": curves,
            }
            write_once(report / "selection.json", plan)
            plan_hash = sha256(report / "selection.json")
            write_once(
                report / "selected-by-k.json",
                {
                    "selection_sha256": plan_hash,
                    "choices": {lane: entry["per_k"] for lane, entry in choices.items()},
                },
            )
            schedule(
                report,
                "final-dev",
                "development",
                development_replay(jobs, [*rows, *strengths]),
                {"selection_sha256": plan_hash},
            )
            schedule(report, "legacy", "legacy", jobs, {"selection_sha256": plan_hash})


if __name__ == "__main__":
    main()
