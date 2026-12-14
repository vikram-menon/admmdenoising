"""Fine-tune two FFDNet arms with the same batches and update count."""

import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.models.ffdnet import HDRTransform, load_pretrained
from admmdenoising.paths import source_file

ARMS = ("uniform", "spatial")


class Corpus:
    """Keep the paired training inputs and noise maps together with one target per layout."""

    def __init__(self, root, metadata):
        """Check file digests, split membership and tensor shapes before the first update."""
        self.observations = metadata["observations"]
        self.targets = {}
        for layout, row in metadata["target"].items():
            with self.verify_load(root, row) as data:
                self.targets[layout] = data["reference"]
        self.inputs = []
        self.sigmas = []
        for row in self.observations:
            with self.verify_load(root, row) as data:
                self.inputs.append(data["inputs"])
                self.sigmas.append(data["spatial_sigma"])
        if len(self.targets) != 12 or len(self.inputs) != 72 or metadata["split"] != "training":
            raise ValueError("Expected the frozen 12-layout training corpus")
        variants = len(metadata["input_steps"])
        for row, image, sigma in zip(self.observations, self.inputs, self.sigmas, strict=True):
            target = self.targets[row["layout"]]
            if (
                image.shape != (variants, *target.shape)
                or sigma.shape != target.shape[:2]
                or target.ndim != 3
                or target.shape[-1] != 3
                or not all(np.isfinite(value).all() for value in (image, sigma, target))
            ):
                raise ValueError(f"Malformed training data for {row['case']}")

    @staticmethod
    def verify_load(root, row):
        """Verify the training file before using its arrays in a batch."""
        path = root / row["file"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Training corpus hash mismatch: {path}")
        return np.load(path, allow_pickle=False)

    def batch(self, config, update, device):
        # Derive the minibatch directly from its index so resumes do not skip or repeat data.
        """Assemble matching inputs, targets and conditioning for the two network arms."""
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], update]))
        patch = config["patch_size"]
        inputs, targets, maps = [], [], []
        for _ in range(config["batch_size"]):
            index = int(rng.integers(len(self.inputs)))
            samples = self.inputs[index]
            variant = int(rng.integers(len(samples)))
            region = np.s_[:, :]
            if patch is not None:
                height, width = samples.shape[1:3]
                top = 2 * int(rng.integers((height - patch) // 2 + 1))
                left = 2 * int(rng.integers((width - patch) // 2 + 1))
                # Even crop origins preserve the full-image FFDNet pixel packing.
                region = np.s_[top : top + patch, left : left + patch]
            inputs.append(samples[variant][region])
            targets.append(self.targets[self.observations[index]["layout"]][region])
            maps.append(self.sigmas[index][region])
        arrays = [
            np.stack(inputs).transpose(0, 3, 1, 2),
            np.stack(targets).transpose(0, 3, 1, 2),
            np.stack(maps)[:, None],
        ]
        return tuple(torch.as_tensor(array, device=device, dtype=torch.float32) for array in arrays)


def save_checkpoint(path, state):
    """Persist training state so optimization can resume at this update."""
    pending = path.with_suffix(".pending.pt")
    torch.save(state, pending)
    pending.replace(path)


def loss_region(config):
    """Select the image region that contributes to the supervised loss."""
    patch, border = config["patch_size"], config["loss_border"]
    if patch is None:
        if border != 0:
            raise ValueError("Full-frame training must include every pixel in the loss")
    elif patch < 2 or patch % 2 or not 0 <= 2 * border < patch:
        raise ValueError("Invalid crop shape or border")
    return np.s_[..., border:-border, border:-border] if border else np.s_[...]


def train(args):
    """Fine-tune the two arms on the same draw sequence and checkpoint progress."""
    start_time = perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    metadata_path = args.corpus / "corpus.json"
    metadata = read_json(metadata_path)
    settings = read_json(args.settings)
    config = read_json(args.training_config)
    # Existing corpus files contain full frames. Only the captured steps affect their content.
    if metadata["input_steps"] != [0, *config["iterate_steps"]] or metadata[
        "settings_sha256"
    ] != sha256(args.settings):
        raise ValueError("The corpus was prepared for a different experiment")
    interior = loss_region(config)
    if min(config["updates_per_arm"], config["batch_size"], config["checkpoint_every"]) < 1:
        raise ValueError("Invalid training budget")
    provenance = {
        "corpus_sha256": sha256(metadata_path),
        "settings_sha256": sha256(args.settings),
        "pretrained_sha256": sha256(args.checkpoint),
        "training": config,
        "source_sha256": {
            name: sha256(source_file(name))
            for name in ("training.py", "ffdnet.py", "experiment_data.py")
        },
        "device": args.device,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "accelerator": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda")
        else platform.processor(),
        "threads": args.threads,
    }
    if provenance["pretrained_sha256"] != metadata["pretrained_sha256"]:
        raise ValueError("Corpus and training checkpoint have different origins")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    status = output / "status.json"
    # Start both arms from identical weights but keep separate parameters and Adam moments.
    models = {arm: load_pretrained(args.checkpoint, args.device).train() for arm in ARMS}
    if args.device.startswith("cuda"):
        for model in models.values():
            model.to(memory_format=torch.channels_last)
    optimizers = {
        arm: torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        for arm, model in models.items()
    }
    update, losses = 0, {arm: [] for arm in ARMS}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device, weights_only=True)
        if state["provenance"] != provenance:
            raise ValueError(
                "Checkpoint provenance changed; use the original environment or a fresh output"
            )
        update, losses = state["update"], state["losses"]
        for arm in ARMS:
            models[arm].load_state_dict(state["model"][arm], strict=True)
            optimizers[arm].load_state_dict(state["adam"][arm])

    corpus = Corpus(args.corpus, metadata)
    selection = settings["ffdnet"]
    transform = HDRTransform(selection["knee"], selection["fixed"]["ffdnet_white"])
    sigma = torch.full((1, 1, 1, 1), selection["sigma_255"] / 255, device=args.device)
    objective = nn.L1Loss()

    def record():
        """Persist the current model states and provenance together."""
        save_checkpoint(
            checkpoint,
            {
                "provenance": provenance,
                "update": update,
                "losses": losses,
                "model": {arm: model.state_dict() for arm, model in models.items()},
                "adam": {arm: optimizer.state_dict() for arm, optimizer in optimizers.items()},
            },
        )
        write_json(
            status,
            {
                "provenance": provenance,
                "updates_per_arm": update,
                "target_updates_per_arm": config["updates_per_arm"],
                "checkpoint_sha256": sha256(checkpoint),
                "recent_encoded_l1": {
                    arm: float(np.mean(losses[arm][-config["checkpoint_every"] :])) for arm in ARMS
                }
                if update
                else {},
            },
        )

    goal = config["updates_per_arm"]
    if args.updates_this_run is not None:
        goal = min(goal, update + args.updates_this_run)
    while (
        update < goal
        and (args.seconds is None or perf_counter() - start_time < args.seconds)
        and (args.stop_file is None or not args.stop_file.exists())
    ):
        x, target, conditioning = corpus.batch(config, update, args.device)
        x, target = transform.encode(x), transform.encode(target)
        # Update both arms before advancing the shared batch index or checkpointing.
        for arm, noise in zip(ARMS, (sigma, conditioning), strict=True):
            optimizer = optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            encoded = models[arm](x, noise)
            loss = objective(encoded[interior], target[interior])
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(
                    f"{arm} loss became nonfinite at paired update {update + 1}"
                )
            loss.backward()
            optimizer.step()
            losses[arm].append(value)
        update += 1
        if update % config["checkpoint_every"] == 0:
            record()
            print(f"Completed {update} paired updates", flush=True)
    record()
    print(f"Saved {update} updates per arm to {checkpoint}", flush=True)


def main():
    """Configure paired fine-tuning and resume from the latest compatible checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--updates-this-run", type=int)
    args = parser.parse_args()
    if args.updates_this_run is not None and args.updates_this_run < 1:
        parser.error("Expected a positive number of updates")
    train(args)


if __name__ == "__main__":
    main()
