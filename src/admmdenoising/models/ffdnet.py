"""Color FFDNet with fixed HDR encoding and optional spatial noise conditioning."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PRETRAINED_SHA256 = "286f04f7e3a20254c067ba95efb5d3339f4fc8a09a365a93cd469184d4cdb279"


class ColorFFDNet(nn.Module):
    """Match the published KAIR color checkpoint's 12 convolution layers."""

    def __init__(self):
        """Construct the convolution stack for twelve packed color planes and one noise plane."""
        super().__init__()
        layers = [nn.Conv2d(13, 96, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(10):
            layers.extend([nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(inplace=True)])
        layers.append(nn.Conv2d(96, 12, 3, padding=1))
        self.model = nn.Sequential(*layers)

    def forward(self, image, sigma):
        """Pack the image and noise field for the pretrained color network.

        Each two-by-two RGB block becomes twelve channels at half resolution. Append the noise
        level as channel thirteen. A spatial noise field is averaged over each block while a
        scalar is broadcast over all blocks. Restore the original height and width after the
        convolutions.
        """
        height, width = image.shape[-2:]
        # Pad only the bottom and right to complete odd blocks without moving the pixel origin.
        pad = (0, width % 2, 0, height % 2)
        packed = F.pixel_unshuffle(F.pad(image, pad, mode="replicate"), 2)
        # FFDNet takes one noise value per 2 x 2 block of the original image.
        if sigma.shape[-2:] != (1, 1):
            sigma = F.avg_pool2d(F.pad(sigma, pad, mode="replicate"), 2)
        sigma = sigma.expand(image.shape[0], 1, *packed.shape[-2:])
        return F.pixel_shuffle(self.model(torch.cat((packed, sigma), dim=1)), 2)[
            ..., :height, :width
        ]


def load_pretrained(checkpoint, device):
    """Verify the published weight digest before loading the evaluation network."""
    with Path(checkpoint).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != PRETRAINED_SHA256:
        raise ValueError("FFDNet checkpoint does not match the published color weights")
    model = ColorFFDNet()
    model.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True
    )
    return model.to(device).eval()


@dataclass(frozen=True)
class HDRTransform:
    """Set the compression scale and clipping point shared by training and inference."""

    knee: float
    white: float

    def encode(self, image):
        """Compress nonnegative linear radiance into the network's bounded asinh domain."""
        return torch.asinh(image.clamp(0, self.white) / self.knee) / np.arcsinh(
            self.white / self.knee
        )

    def decode(self, image):
        """Invert the bounded asinh mapping after clipping network output."""
        return self.knee * torch.sinh(image.clamp(0, 1) * np.arcsinh(self.white / self.knee))


def sigma_tensor(sigma, device):
    """Place scalar or per-pixel conditioning on the model device with batch and channel axes."""
    value = torch.as_tensor(sigma, dtype=torch.float32, device=device)
    return value.reshape(1, 1, 1, 1) if value.ndim == 0 else value[None, None]


def spatial_sigma(penalty, rho, sigma):
    # High-penalty pixels receive stronger denoising in this separate experiment.
    """Convert relative penalty to noise scale and clip to the network's training range."""
    return (sigma * np.sqrt(penalty / rho)).clip(0, 75 / 255).astype(np.float32)


class FFDNetDenoiser:
    """Adapt a fixed network and noise field to the solver's single-image callback."""

    def __init__(self, model, transform, sigma):
        """Bind a trained network to a fixed radiance transform and noise field."""
        self.model = model
        self.device = next(model.parameters()).device
        self.transform = transform
        self.sigma = sigma_tensor(sigma, self.device)

    @torch.inference_mode()
    def __call__(self, image):
        """Denoise one HWC frame and return linear RGB on the CPU."""
        value = torch.as_tensor(image, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        output = self.transform.decode(self.model(self.transform.encode(value[None]), self.sigma))
        return output[0].permute(1, 2, 0).contiguous().cpu().numpy()
