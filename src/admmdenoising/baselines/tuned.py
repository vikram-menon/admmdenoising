"""Evaluate the two fine-tuned and corresponding frozen FFDNet models."""

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

from admmdenoising.core.experiment_data import cases, read_json, sha256, write_json
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import (
    ColorFFDNet,
    FFDNetDenoiser,
    HDRTransform,
    load_pretrained,
    spatial_sigma,
)
from admmdenoising.paths import source_file

from .development import make_scores, measure, rank, run_phase, timed
from .training import ARMS


def main():
    """Compare trained and frozen models with the same pilot solver settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/renders"))
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--training-status", type=Path, required=True)
    parser.add_argument("--trained-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout"), default="heldout")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    settings = read_json(args.settings)
    status = read_json(args.training_status)
    checkpoint_hash = sha256(args.trained_checkpoint)
    if checkpoint_hash != status["checkpoint_sha256"]:
        raise ValueError("Fine-tuned checkpoint does not match the verified training export")
    state = torch.load(args.trained_checkpoint, weights_only=True, map_location="cpu")
    provenance = state["provenance"]
    if (
        provenance != status["provenance"]
        or provenance["settings_sha256"] != sha256(args.settings)
        or provenance["pretrained_sha256"] != sha256(args.checkpoint)
        or state["update"] != provenance["training"]["updates_per_arm"]
        or status["updates_per_arm"] != state["update"]
    ):
        raise ValueError("Expected both arms of the completed, matching fine-tuning run")

    data_hash = sha256(args.data / "dataset.json")
    if data_hash != settings["dataset_sha256"]:
        raise ValueError("Evaluation must use the frozen dataset")
    data = list(cases(args.data, args.split))
    expected = {"development": 18, "heldout": 12}[args.split]
    if len(data) != expected:
        raise ValueError(f"Expected {expected} {args.split} observations")
    metadata = {
        "dataset_sha256": data_hash,
        "settings_sha256": sha256(args.settings),
        "checkpoint_sha256": checkpoint_hash,
        "pretrained_sha256": provenance["pretrained_sha256"],
        "split": args.split,
        "threads": args.threads,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "source_sha256": {
            name: sha256(source_file(name))
            for name in (
                "tuned.py",
                "development.py",
                "ffdnet.py",
                "metrics.py",
                "solver.py",
                "weights.py",
                "experiment_data.py",
            )
        },
    }
    run_path = args.output / "run.json"
    if run_path.exists() and read_json(run_path) != metadata:
        raise ValueError("Use a new output folder after an input, code, or environment change")
    write_json(run_path, metadata)
    frozen = load_pretrained(args.checkpoint, "cpu")
    tuned = {}
    for arm in ARMS:
        model = ColorFFDNet().eval()
        model.load_state_dict(state["model"][arm], strict=True)
        tuned[arm] = model
    selection = settings["ffdnet"]
    config = selection["fixed"]
    rho = selection["rho"]
    sigma = selection["sigma_255"] / 255
    kind, strength = selection["maps"][0]
    transform = HDRTransform(selection["knee"], config["ffdnet_white"])

    def evaluate(case, bundle, hdr):
        """Compare frozen and tuned weights under both noise inputs with one solver penalty."""
        raw = bundle["beauty"]

        def weights():
            """Rebuild the development-selected map from this frame's low-sample guides."""
            return penalty_map(make_scores(bundle, config)[kind], rho, strength)

        weight, weight_seconds = timed(weights)
        spatial, spatial_seconds = timed(lambda: spatial_sigma(weight, rho, sigma))
        results, images = {}, {"raw": raw, "weight": weight}
        # Reuse the computed map but charge each arm for the preparation it would need alone.
        for arm, noise, extra in (("uniform", sigma, 0), ("spatial", spatial, spatial_seconds)):
            for name, model in ((f"frozen-{arm}", frozen), (f"tuned-{arm}", tuned[arm])):
                denoise, adapter_seconds = timed(lambda: FFDNetDenoiser(model, transform, noise))
                denoise(raw)
                solution, seconds = timed(lambda: solve(raw, weight, denoise, config["iterations"]))
                results[name] = measure(
                    hdr,
                    solution.image,
                    weight_seconds + extra + adapter_seconds + seconds,
                    solution.history,
                )
                images[name] = solution.image
        return results, images

    rows = run_phase(args.output, "comparison", data, config, evaluate, save=True)
    write_json(
        args.output / "summary.json",
        {"cases": len(rows), "ranking": rank(rows, rows[0]["results"])},
    )


if __name__ == "__main__":
    main()
