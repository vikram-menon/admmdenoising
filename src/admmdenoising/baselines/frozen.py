"""Compare frozen denoisers with each penalty on the same render observations."""

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

from admmdenoising.core.experiment_data import cases, read_json, sha256, write_json
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import confidence_blend, penalty_map, shuffle_map
from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform, load_pretrained, spatial_sigma
from admmdenoising.models.oidn import OIDN
from admmdenoising.paths import source_file

from .development import make_scores, measure, rank, run_phase, timed


def compare_case(bundle, hdr, model, oidn, settings):
    """Score FFDNet and guided OIDN on one shared observation and retain their linear outputs."""
    selection = settings["ffdnet"]
    config = selection["fixed"]
    raw = bundle["beauty"]
    transform = HDRTransform(selection["knee"], config["ffdnet_white"])
    sigma = selection["sigma_255"] / 255
    rho = selection["rho"]
    iterations = config["iterations"]
    best_map, _ = selection["maps"][0]
    scores, stat_seconds = timed(lambda: make_scores(bundle, config))
    results, images = {}, {"raw": raw}

    def one_pass(name, denoise, setup_seconds=0):
        """Save the direct baseline and return its runtime for the blend comparison."""
        image, seconds = timed(lambda: denoise(raw))
        results[name] = measure(hdr, image, setup_seconds + seconds)
        images[name] = image
        return seconds

    def iterate(name, denoise, weight, setup_seconds=0):
        """Store the final ADMM image, residual history and cost including map or filter setup."""
        solution, seconds = timed(lambda: solve(raw, weight, denoise, iterations))
        results[name] = measure(hdr, solution.image, setup_seconds + seconds, solution.history)
        images[name] = solution.image

    cnn = FFDNetDenoiser(model, transform, sigma)
    cnn(raw)
    cnn_once_seconds = one_pass("ffdnet-one-pass", cnn)
    iterate("ffdnet-scalar", cnn, rho)
    for kind, strength in selection["maps"]:
        weight, map_seconds = timed(lambda: penalty_map(scores[kind], rho, strength))
        images[f"weight-{kind}"] = weight
        iterate(f"ffdnet-{kind}", cnn, weight, stat_seconds + map_seconds)
        # Only the winning map gets conditioning, placement and single-blend controls.
        if kind == best_map:
            spatial, spatial_seconds = timed(
                lambda: FFDNetDenoiser(model, transform, spatial_sigma(weight, rho, sigma))
            )
            iterate("ffdnet-spatial", spatial, weight, stat_seconds + map_seconds + spatial_seconds)
            shuffled, shuffle_seconds = timed(lambda: shuffle_map(weight, config["shuffle_seed"]))
            images["weight-shuffled"] = shuffled
            iterate("ffdnet-shuffled", cnn, shuffled, stat_seconds + map_seconds + shuffle_seconds)
            blended, blend_seconds = timed(
                lambda: confidence_blend(raw, images["ffdnet-one-pass"], weight)
            )
            images["ffdnet-confidence-blend"] = blended
            results["ffdnet-confidence-blend"] = measure(
                hdr, blended, stat_seconds + map_seconds + cnn_once_seconds + blend_seconds
            )

    native_filter, setup = timed(lambda: oidn.filter(bundle["albedo"], bundle["normal"]))
    with native_filter as native:
        # All OIDN arms use the exact same filter, albedo and normals for this render.
        native(raw)
        one_pass("oidn-one-pass", native, setup)
        iterate("oidn-scalar", native, settings["oidn_rho"], setup)
        for kind, strength in selection["maps"]:
            weight, map_seconds = timed(
                lambda: penalty_map(scores[kind], settings["oidn_rho"], strength)
            )
            iterate(f"oidn-{kind}", native, weight, setup + stat_seconds + map_seconds)
    return results, images


def main():
    """Calibrate OIDN or evaluate the fixed methods on the requested pilot cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/renders"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--oidn-library", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--development-selection", type=Path)
    group.add_argument("--frozen-settings", type=Path)
    args = parser.parse_args()
    training_calibration = args.development_selection is not None
    split = "development" if training_calibration else "heldout"
    source_settings = args.development_selection if training_calibration else args.frozen_settings
    supplied = read_json(source_settings)
    selection = supplied if training_calibration else supplied["ffdnet"]
    config = selection["fixed"]
    torch.set_num_threads(args.threads)
    model = load_pretrained(args.checkpoint, "cpu")
    data = list(cases(args.data, split))
    if len(data) != (18 if training_calibration else 12):
        raise ValueError(f"Unexpected case count for {split}")

    with OIDN(args.oidn_library, args.threads) as oidn:
        run = {
            "split": split,
            "settings_sha256": sha256(source_settings),
            "dataset_sha256": sha256(args.data / "dataset.json"),
            "platform": platform.platform(),
            "checkpoint_sha256": sha256(args.checkpoint),
            "oidn_version": oidn.version,
            "oidn_library_sha256": sha256(args.oidn_library),
            "threads": args.threads,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "source_sha256": {
                name: sha256(source_file(name))
                for name in (
                    "frozen.py",
                    "oidn.py",
                    "development.py",
                    "ffdnet.py",
                    "experiment_data.py",
                    "metrics.py",
                    "solver.py",
                    "weights.py",
                )
            },
        }
        path = args.output / "run.json"
        if path.exists() and read_json(path) != run:
            raise ValueError(
                "Choose a new output folder after a code, dependency, or setting change"
            )
        write_json(path, run)
        if training_calibration:
            candidates = {f"{rho:g}": rho for rho in config["scalar_penalties"]}

            def calibrate(case, bundle, hdr):
                """Sweep scalar OIDN penalties with one guide pair per calibration frame."""
                raw = bundle["beauty"]
                results = {}
                native_filter, setup = timed(
                    lambda: oidn.filter(bundle["albedo"], bundle["normal"])
                )
                with native_filter as denoise:
                    denoise(raw)
                    for label, rho in candidates.items():
                        solution, seconds = timed(
                            lambda: solve(raw, rho, denoise, config["iterations"])
                        )
                        results[label] = measure(
                            hdr, solution.image, setup + seconds, solution.history
                        )
                return results, {}

            rows = run_phase(args.output, "oidn-calibration", data, config, calibrate)
            ranking = rank(rows, candidates)
            settings = {
                "ffdnet": selection,
                "oidn_rho": candidates[ranking[0]["setting"]],
                "oidn_ranking": ranking,
                "oidn_version": oidn.version,
                "dataset_sha256": run["dataset_sha256"],
                "calibration_run_sha256": sha256(path),
            }
        else:
            settings = supplied
            if (
                oidn.version != settings["oidn_version"]
                or run["dataset_sha256"] != settings["dataset_sha256"]
            ):
                raise ValueError(
                    "Held-out evaluation must use the frozen OIDN and dataset versions"
                )
        rows = run_phase(
            args.output,
            "comparison",
            data,
            config,
            lambda case, bundle, hdr: compare_case(bundle, hdr, model, oidn, settings),
            save=True,
        )
    write_json(
        args.output / "summary.json",
        {"cases": len(rows), "ranking": rank(rows, rows[0]["results"])},
    )
    if training_calibration:
        write_json(args.output / "frozen-settings.json", settings)


if __name__ == "__main__":
    main()
