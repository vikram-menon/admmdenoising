"""Prepare the same render and PnP inputs for both fine-tuning arms."""

import argparse
from pathlib import Path

import numpy as np
import torch

from admmdenoising.core.experiment_data import cases, read_json, save_images, sha256, write_json
from admmdenoising.core.solver import solve
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform, load_pretrained, spatial_sigma
from admmdenoising.paths import source_file

from .development import make_scores


def prepare(data_root, output, settings_path, training_path, checkpoint, threads):
    """Cache raw and intermediate training inputs with their shared targets and noise maps."""
    torch.set_num_threads(threads)
    settings = read_json(settings_path)
    training = read_json(training_path)
    selection = settings["ffdnet"]
    config = selection["fixed"]
    steps = training["iterate_steps"]
    if len(set(steps)) != len(steps) or any(
        step < 2 or step > config["iterations"] for step in steps
    ):
        raise ValueError(
            "Training iterate steps must be distinct and within the frozen solver budget"
        )
    dataset_sha = sha256(data_root / "dataset.json")
    if dataset_sha != settings["dataset_sha256"]:
        raise ValueError("Training must use the training split from the frozen dataset")
    model = load_pretrained(checkpoint, "cpu")
    sigma = selection["sigma_255"] / 255
    denoise = FFDNetDenoiser(model, HDRTransform(selection["knee"], config["ffdnet_white"]), sigma)
    kind, strength = selection["maps"][0]
    rho = selection["rho"]
    data = list(cases(data_root, "training"))
    if len(data) != 72 or len({case.layout for case in data}) != 12:
        raise ValueError("Expected 12 distinct training layouts and 72 observations")

    metadata = {
        "settings_sha256": sha256(settings_path),
        "dataset_sha256": dataset_sha,
        "pretrained_sha256": sha256(checkpoint),
        "training": training,
        "split": "training",
        "source_sha256": {
            name: sha256(source_file(name))
            for name in (
                "training_data.py",
                "solver.py",
                "ffdnet.py",
                "weights.py",
                "development.py",
                "experiment_data.py",
            )
        },
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "threads": threads,
    }
    metadata_path = output / "preparation.json"
    if metadata_path.exists() and read_json(metadata_path) != metadata:
        raise ValueError("Use a new corpus directory when its configuration changes")
    write_json(metadata_path, metadata)
    observations, targets = [], {}
    for case in data:
        target = output / case.layout / "target.npz"
        if case.layout not in targets:
            if not target.exists():
                save_images(target, reference=case.reference())
            targets[case.layout] = {
                "file": target.relative_to(output).as_posix(),
                "sha256": sha256(target),
            }
        destination = output / case.key / "inputs.npz"
        if not destination.is_file():
            bundle = case.observation()
            raw = bundle["beauty"]
            weight = penalty_map(make_scores(bundle, config)[kind], rho, strength)
            # Index zero always denotes the original observation,
            # independent of the selected steps.
            inputs = {0: raw}

            def capture(step, value):
                """Retain only the requested intermediate inputs."""
                if step in steps:
                    inputs[step] = value

            # Collect denoiser inputs x + u from one shared frozen uniform run.
            solve(raw, weight, denoise, max(steps), observe_input=capture)
            if any(np.array_equal(raw, inputs[step]) for step in steps):
                raise ValueError(f"Expected representative noninitial iterates for {case.key}")
            save_images(
                destination,
                inputs=np.stack([inputs[step] for step in [0, *steps]]),
                spatial_sigma=spatial_sigma(weight, rho, sigma),
            )
            print(f"Prepared {case.key}", flush=True)
        observations.append(
            {
                "case": case.key,
                "layout": case.layout,
                "spp": case.spp,
                "repeat": case.repeat,
                "input_sha256": case.input_record["sha256"],
                "file": destination.relative_to(output).as_posix(),
                "sha256": sha256(destination),
            }
        )

    write_json(
        output / "corpus.json",
        {**metadata, "target": targets, "observations": observations, "input_steps": [0, *steps]},
    )


def main():
    """Build the pilot training corpus from the selected settings and pretrained weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/renders"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training/corpus"))
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument(
        "--training-config", type=Path, default=Path("configs/pilot/patch_training.json")
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    prepare(
        args.data, args.output, args.settings, args.training_config, args.checkpoint, args.threads
    )


if __name__ == "__main__":
    main()
