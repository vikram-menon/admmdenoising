"""Select frozen FFDNet settings and rank penalty maps using development layouts."""

import argparse
import platform
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from admmdenoising.core.experiment_data import cases, read_json, save_images, sha256, write_json
from admmdenoising.core.metrics import HDRMetrics
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import (
    MAPS,
    confidence_blend,
    penalty_map,
    sample_scores,
    shuffle_map,
)
from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform, load_pretrained
from admmdenoising.paths import source_file


def timed(predict):
    """Return the callable's result together with elapsed wall-clock seconds."""
    started = perf_counter()
    output = predict()
    return output, perf_counter() - started


def identity(case):
    """Record the observation key, sampling budget and input digest alongside its timing."""
    return {
        "case": case.key,
        "layout": case.layout,
        "family": case.family,
        "spp": case.spp,
        "repeat": case.repeat,
        "render_seconds": case.render_seconds,
        "input_sha256": case.input_record["sha256"],
    }


def measure(metrics, image, seconds, history=()):
    """Attach elapsed time and per-iteration diagnostics to the image scores."""
    return {
        **metrics.measure(image),
        "method_seconds": seconds,
        "history": [asdict(step) for step in history],
    }


def rank(entries, candidates):
    # Give each scene, spp and seed equal weight through paired relative RMSE.
    """Order the development candidates by the selected error statistic."""
    return sorted(
        (
            {
                "setting": candidate,
                "mean_relative_rgb_rmse": float(
                    np.mean(
                        [
                            row["results"][candidate]["rgb_rmse"]
                            / row["results"]["raw"]["rgb_rmse"]
                            for row in entries
                        ]
                    )
                ),
            }
            for candidate in candidates
        ),
        key=lambda row: (row["mean_relative_rgb_rmse"], row["setting"]),
    )


def run_phase(output, name, data, config, process, *, save=False):
    """Resume a sweep by case, saving the raw baseline alongside every candidate."""
    rows = []
    for case in data:
        path = output / name / case.key / "metrics.json"
        images = path.with_name("images.npz")
        if path.exists() and (not save or images.exists()):
            rows.append(read_json(path))
            continue
        bundle = case.observation()
        raw = bundle["beauty"]
        hdr = HDRMetrics(case.reference(), bundle["samples"], config)
        results, predictions = process(case, bundle, hdr)
        row = {**identity(case), "results": {"raw": measure(hdr, raw, 0), **results}}
        if save:
            save_images(images, **predictions)
        write_json(path, row)
        rows.append(row)
        print(f"{name}: {case.key}", flush=True)
    return rows


def map_candidates(config):
    """Enumerate candidate penalty maps for development evaluation."""
    return {
        f"{name}@{strength:g}": (name, strength)
        for name, strength in product(MAPS, config["map_strengths"])
    }


def make_scores(bundle, config):
    """Estimate the candidate statistics from low-sample render channels."""
    return sample_scores(
        bundle["samples"],
        bundle["normal"],
        bundle["depth"],
        bundle["albedo"],
        config["brightness_floor"],
    )


def main():
    """Calibrate encoding and noise, rank penalties, then save the matched controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/renders"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/development"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot/development.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load_pretrained(args.checkpoint, args.device)
    config = read_json(args.config)
    data = list(cases(args.data, "development"))
    if len(data) != 18:
        raise ValueError("Expected 18 development observations")
    run = {
        "config": config,
        "dataset_sha256": sha256(args.data / "dataset.json"),
        "checkpoint_sha256": sha256(args.checkpoint),
        "platform": platform.platform(),
        "device": args.device,
        "threads": args.threads,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "source_sha256": {
            name: sha256(source_file(name))
            for name in (
                "development.py",
                "ffdnet.py",
                "experiment_data.py",
                "metrics.py",
                "solver.py",
                "weights.py",
            )
        },
    }
    run_path = args.output / "run.json"
    if run_path.exists() and read_json(run_path) != run:
        raise ValueError(
            "Use a new output folder when the run configuration, input, or code changes"
        )
    write_json(run_path, run)

    encoding_candidates = {
        f"{knee:g}/{sigma}": (knee, sigma)
        for knee, sigma in product(config["ffdnet_knees"], config["ffdnet_sigmas_255"])
    }
    iterations = config["iterations"]

    def adapter(knee, sigma):
        """Bind the candidate noise scale and transform to the fixed network."""
        return FFDNetDenoiser(model, HDRTransform(knee, config["ffdnet_white"]), sigma / 255)

    def calibrate(case, bundle, hdr):
        """Measure the single-pass model at each candidate noise scale."""
        raw = bundle["beauty"]
        adapter(*next(iter(encoding_candidates.values())))(raw)
        results = {}
        for name, setting in encoding_candidates.items():
            denoise = adapter(*setting)
            output, seconds = timed(lambda: denoise(raw))
            results[name] = measure(hdr, output, seconds)
        return results, {}

    rows = run_phase(args.output, "encoding", data, config, calibrate)
    encoding_rank = rank(rows, encoding_candidates)
    knee, sigma = encoding_candidates[encoding_rank[0]["setting"]]
    denoise = adapter(knee, sigma)
    scalar_candidates = {f"{rho:g}": rho for rho in config["scalar_penalties"]}

    def scalar(case, bundle, hdr):
        """Evaluate constant penalties before allowing spatial variation."""
        raw = bundle["beauty"]
        denoise(raw)
        results = {}
        for name, rho in scalar_candidates.items():
            result, seconds = timed(lambda: solve(raw, rho, denoise, iterations))
            results[name] = measure(hdr, result.image, seconds, result.history)
        return results, {}

    rows = run_phase(args.output, "scalar", data, config, scalar)
    scalar_rank = rank(rows, scalar_candidates)
    rho = scalar_candidates[scalar_rank[0]["setting"]]
    candidates = map_candidates(config)

    def ablate(case, bundle, hdr):
        """Evaluate one map choice while keeping the denoiser fixed."""
        raw = bundle["beauty"]
        denoise(raw)
        scores, scored_seconds = timed(lambda: make_scores(bundle, config))
        results = {}
        for name, (kind, strength) in candidates.items():
            weight, map_seconds = timed(lambda: penalty_map(scores[kind], rho, strength))
            result, seconds = timed(lambda: solve(raw, weight, denoise, iterations))
            results[name] = measure(
                hdr, result.image, scored_seconds + map_seconds + seconds, result.history
            )
        return results, {}

    rows = run_phase(args.output, "map-sweep", data, config, ablate)
    map_rank = rank(rows, candidates)
    selected_maps = {}
    for row in map_rank:
        kind, strength = candidates[row["setting"]]
        selected_maps.setdefault(kind, strength)
    selected_maps = list(selected_maps.items())[:2]
    winner, strength = selected_maps[0]

    def controls(case, bundle, hdr):
        """Compare the winning map with a shuffle, a single blend and constant penalties."""
        raw = bundle["beauty"]
        # Warm the network before timing the baselines.
        denoise(raw)
        scores, score_seconds = timed(lambda: make_scores(bundle, config))
        weight, map_seconds = timed(lambda: penalty_map(scores[winner], rho, strength))
        shuffled, shuffle_seconds = timed(lambda: shuffle_map(weight, config["shuffle_seed"]))
        one_pass, once_seconds = timed(lambda: denoise(raw))
        blended, blend_seconds = timed(lambda: confidence_blend(raw, one_pass, weight))
        results = {
            "one-pass": measure(hdr, one_pass, once_seconds),
            "confidence-blend": measure(
                hdr, blended, score_seconds + map_seconds + once_seconds + blend_seconds
            ),
        }
        predictions = {
            "raw": raw,
            "one_pass": one_pass,
            "confidence_blend": blended,
            "diagonal_weight": weight,
            "shuffled_weight": shuffled,
        }
        for name, penalty, extra in (
            ("scalar", rho, 0),
            ("diagonal", weight, score_seconds + map_seconds),
            ("shuffled", shuffled, score_seconds + map_seconds + shuffle_seconds),
        ):
            result, seconds = timed(lambda: solve(raw, penalty, denoise, iterations))
            results[name] = measure(hdr, result.image, extra + seconds, result.history)
            predictions[name] = result.image
        return results, predictions

    run_phase(args.output, "controls", data, config, controls, save=True)
    selection = {
        "knee": knee,
        "sigma_255": sigma,
        "rho": rho,
        "maps": [list(row) for row in selected_maps],
        "fixed": config,
        "encoding_ranking": encoding_rank,
        "scalar_ranking": scalar_rank,
        "map_ranking": map_rank,
        "run_sha256": sha256(run_path),
    }
    write_json(args.output / "selection.json", selection)
    print(
        f"Selected FFDNet knee {knee}, sigma {sigma}/255, rho {rho}, maps {selected_maps}",
        flush=True,
    )


if __name__ == "__main__":
    main()
