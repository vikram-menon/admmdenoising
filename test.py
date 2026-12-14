import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from admm import get_pp_info_mat, pnp_admm
from common import SceneFileNameConfig, parse_scene, save_png, psnr, rel_mse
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
            raise FileNotFoundError("Invalid checkpoint path.")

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
    penalties = [0.5, 1, 2, 4]


    results: dict[str, dict[int, dict[str, float]]] = {}
    for scene_path in scene_paths:
        scene = parse_scene(scene_path, a.reference_spp, a.rendered_spps, config = a.scene_config)
        results[scene.name] = {}
        scene_dir = a.out / scene.name
        scene_dir.mkdir(parents = True, exist_ok = True)
        _, reference = scene.reference
        for spp, buckets in scene.buckets.items():
            spp_dir = scene_dir / str(spp)
            spp_dir.mkdir(parents = True, exist_ok = True)
            results[scene.name][spp] = {}
            noisy = buckets.mean(axis = 0)
            identity_omega = np.broadcast_to(np.eye(3, dtype = np.float32), (noisy.shape[0], noisy.shape[1], 3, 3)).copy()
            best_psnr = 0
            best_img_learned = torch.empty(1)
            for p in penalties:
                learned_omega = get_pp_info_mat(buckets, scene.aux, network, device, spp)
                img_learned = pnp_admm(noisy, learned_omega, device, num_iters = 10)
                psnr_learned = psnr(img_learned, reference)
                if psnr_learned > best_psnr:
                    best_psnr, best_img_learned = psnr_learned, img_learned

            img_identity = pnp_admm(noisy, identity_omega, device, num_iters = 10)
            results[scene.name][spp]["noisy"] = psnr(noisy, reference)
            results[scene.name][spp]["identity"] = psnr(img_identity, reference)
            results[scene.name][spp]["learned"] = psnr(best_img_learned, reference)

            save_png(spp_dir / "noisy.png", noisy)
            save_png(spp_dir / "identity.png", img_identity)
            save_png(spp_dir / "learned.png", best_img_learned)
            save_png(spp_dir / "reference.png", reference)

    with open(a.out / "test_results.json", "w") as f:
        json.dump(results, f, indent = 4)



if __name__ == "__main__":
    main()