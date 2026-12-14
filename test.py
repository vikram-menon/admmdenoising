import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from admm import pnp_admm_network
from common import SceneFileNameConfig, parse_scene
from unet import InformationNetwork


@dataclass
class Args:
    scenes: Path
    checkpoint: Path
    out: Path = Path("output")
    num_scenes: int = 5
    img_len: int = 256
    num_buckets: int = 8
    rendered_spps: tuple[int,...] = (8, 16, 64, 256)
    reference_spp: int = 4096
    seed: int = 42
    scene_config: SceneFileNameConfig = field(default_factory = SceneFileNameConfig)


def main():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device {device}")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type = Path, required = True)
    ap_parsed = ap.parse_args()

    if not ap_parsed.config.exists():
        raise FileNotFoundError("Config path is invalid.")

    cfg = json.loads(ap_parsed.config.read_text())

    if "scenes" not in cfg:
        raise ValueError("Missing scenes path.")
    else:
        cfg["scenes"] = Path(cfg["scenes"])
        if not cfg["scenes"].exists():
            raise FileNotFoundError("Invalid scenes path.")

    if "checkpoint" not in cfg:
        raise ValueError("Missing checkpoint path.")
    else:
        cfg["checkpoint"] = Path(cfg["checkpoint"])
        if not cfg["checkpoint"].exists():
            raise FileNotFoundError("Invalid scenes path.")

    if "out" in cfg:
        cfg["out"] = Path(cfg["out"])

    if "rendered_spps" in cfg:
        cfg["rendered_spps"] = tuple(cfg["rendered_spps"])

    a = Args(**cfg)
    if not isinstance(a.scene_config, SceneFileNameConfig):
        a.scene_config = SceneFileNameConfig(**a.scene_config)

    ckpt = torch.load(a.checkpoint)
    network = InformationNetwork().to(device)
    network.load_state_dict(ckpt)
    network.eval()
    scene_paths = [p for p in a.scenes.iterdir() if p.is_dir()]

    for scene_path in scene_paths:
        scene = parse_scene(scene_path, a.reference_spp, a.rendered_spps, config = a.scene_config)
        scene_dir = a.out / scene.name
        scene_dir.mkdir(parents = True, exist_ok = True)
        for spp, buckets in scene.buckets.items():
            dirty = buckets.mean(axis = 0)
            clean_linear = pnp_admm_network(dirty, network, spp, device)
            clean = np.clip(clean_linear[..., :3], 0, 1) ** (1 / 2.2)
            Image.fromarray((clean * 255 + 0.5).astype(np.uint8)).save(scene_dir / f"denoised_{spp}.png")


if __name__ == "__main__":
    main()