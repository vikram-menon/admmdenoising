"""Recreate E09 paired fine-tuning from the 240 train-v2 observations."""

from functools import lru_cache

import numpy as np
import torch

from admmdenoising.core.solver import solve
from admmdenoising.models.ffdnet import FFDNetDenoiser
from admmdenoising.studies.intermediate_training.worker import draw
from admmdenoising.studies.pooled_variance.maps import Maps

from .inputs import target
from .reproduce import HDR, network, observations


def corpus(paths, frozen):
    """Cache a training frame's raw input, two solver inputs, target and conditioning."""

    @lru_cache(maxsize=240)
    def example(index):
        """Capture the inputs to calls three and seven of the frozen teacher."""
        path = paths[index]
        with np.load(path) as data:
            bundle = dict(data)
        maps = Maps(bundle, need_pool=False)
        raw = bundle["beauty"]
        frames = [raw]

        def collect(step, frame):
            """Retain only the intermediate inputs sampled during mixed training."""
            if step in (3, 7):
                frames.append(frame)

        solve(raw, maps.weight("firefly", 1, 0.9), frozen, 7, observe_input=collect)
        return frames, target(path.parent).astype("f"), maps.conditioning("spatial", 15)[0]

    return example


def train(assets, seeds, updates, device, out):
    """Use matching mini-batch draws across all four arms and save their final states."""
    if not 1 <= updates <= 1000:
        raise ValueError("Choose between 1 and 1000 updates.")
    paths = observations(assets, "train-v2")
    if len(paths) != 240:
        raise ValueError("Incomplete training corpus")

    def initialize():
        """Start each arm independently at the published color FFDNet weights."""
        return network(assets, "frozen", None, device).to(memory_format=torch.channels_last)

    frames = corpus(paths, FFDNetDenoiser(initialize(), HDR, 15 / 255))

    def tensor(batch):
        """Convert full-resolution linear RGB frames to the bounded training space."""
        return HDR.encode(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device))

    for seed in seeds:
        for group in ("raw-only", "mixed"):
            states = {}
            for mode in ("uniform", "spatial"):
                model = initialize().train()
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                for step in range(updates):
                    # Derive each batch from the seed and update. The raw-only arm ignores the
                    # variant but still sees the same frames in the same order.
                    batch = [(frames(i), v) for i, v in draw(seed, step)]
                    x = tensor(
                        [images[v if group == "mixed" else 0] for (images, _, _), v in batch]
                    )
                    truth = tensor([t for (_, t, _), _ in batch])
                    sigma = torch.full((1, 1, 1, 1), 15 / 255, device=device)
                    if mode == "spatial":
                        sigma = torch.from_numpy(
                            np.stack([c for (_, _, c), _ in batch])[:, None]
                        ).to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.l1_loss(model(x, sigma), truth)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Invalid training loss")
                    loss.backward()
                    optimizer.step()
                states[mode] = model.cpu().state_dict()
            torch.save(
                {"state": {"model": states}, "update": updates, "seed": seed},
                out / f"{group}-{seed}-{updates}.pt",
            )
