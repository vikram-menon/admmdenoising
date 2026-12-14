import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from unet import InformationNetwork


@dataclass
class Scene:
    name: str
    buckets: dict[int, npt.NDArray]
    reference: tuple[int, npt.NDArray]
    aux: npt.NDArray


@dataclass
class SceneFileNameConfig:
    bucket_pattern: str = "buckets_spp{spp}.npy"
    ref_pattern: str = "ref.npy"
    aux_pattern: str = "aux.npy"


def save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_png(path, img):
    try:
        from PIL import Image
        x = np.clip(img[..., :3], 0, 1) ** (1 / 2.2)
        Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(path)
    except Exception as e:
        print(f"  (preview skipped: {e})")

def psnr(x, ref):
    mse = np.mean((np.clip(x, 0, 1) ** (1/2.2) - np.clip(ref, 0, 1) ** (1/2.2)) ** 2)
    return float(10 * np.log10(1 / max(mse, 1e-12)))

def rel_mse(x, ref):
    return float(np.mean((x - ref) ** 2 / (ref ** 2 + 1e-2)))


def parse_scene(path: Path, reference_spp: int, rendered_spps: tuple[int,...], config: SceneFileNameConfig) -> Scene:
    buckets = {}
    ref_path = path / config.ref_pattern
    aux_path = path / config.aux_pattern
    if not ref_path.exists() or not aux_path.exists():
        if not ref_path.exists():
            raise FileNotFoundError("Reference file does not exist.")
        else:
            raise FileNotFoundError("Auxillary file does not exist.")

    for spp in rendered_spps:
        bucket_path = path / config.bucket_pattern.format(spp = spp)
        if not bucket_path.exists():
            raise FileNotFoundError("Bucket file does not exist.")
        buckets[spp] = np.load(bucket_path)

    return Scene(
        name = path.name,
        buckets = buckets,
        reference = (reference_spp, np.load(ref_path)),
        aux = np.load(aux_path)
    )


def hwc_to_chw(img: npt.NDArray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(np.moveaxis(img, -1, -3)))
    return torch.moveaxis(img, -1, -3).contiguous()


def chw_to_hwc(img: npt.NDArray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(np.moveaxis(img, -3, -1)))
    return torch.moveaxis(img, -3, -1).contiguous()


def to_log(img: npt.NDArray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        return torch.from_numpy(np.log1p(img.clip(0, None)).astype(np.float32))
    return img.clamp(min = 0).log1p().float()


def to_lin(img: npt.NDArray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        return torch.from_numpy(np.expm1(img).clip(min = 0).astype(np.float32))
    return img.expm1().clamp(min = 0).float()


def lin_to_net_input(img_linear: npt.NDArray, aux: npt.NDArray, spp: int) -> torch.Tensor:
    num_b = img_linear.shape[0]
    mean = img_linear.mean(axis = 0)
    mean_log = to_log(hwc_to_chw(mean))

    var = np.var(img_linear.astype(np.float64), axis = 0, ddof = 1) / num_b
    log_var = hwc_to_chw(np.log10(var.clip(min = 1e-8)).clip(-8, 4) / 8.0).float()
    aux_chw = hwc_to_chw(aux).float()
    spp_scale = torch.full((1, img_linear.shape[-3], img_linear.shape[-2]), math.log2(spp)/8)
    return torch.concatenate([mean_log, log_var, aux_chw, spp_scale], dim = 0).float()


@torch.no_grad()
def get_pp_info_mat(y_linear: npt.NDArray, aux: npt.NDArray, network: InformationNetwork, device: str, spp: int) -> npt.NDArray:
    network = network.to(device)
    network.eval()
    feat = lin_to_net_input(y_linear, aux, spp)[None].to(device)
    L = network(feat)[0].double().cpu().numpy()

    omega = L @ np.swapaxes(L, -2, -1)
    noisy = y_linear.astype(np.float64).mean(axis = 0)
    norm = 1 + noisy.mean(axis = -1)

    omega /= np.square(norm)[..., None, None]
    tr = np.diagonal(omega, axis1 = -2, axis2 = -1).mean(-1)
    fg = noisy.max(-1) > 0
    return omega / np.median(tr[fg])
