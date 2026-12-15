import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from common import Scene
from dataset import TestDataset, TrainDataset
from unet import InformationNetwork


@dataclass
class SceneFileNameConfig:
    bucket_pattern: str = "buckets_spp{spp}.npy"
    ref_pattern: str = "ref.npy"
    extra_pattern: str = "aux.npy"


@dataclass
class Args:
    scenes: Path
    out: Path = Path("output")
    num_scenes: int = 100
    num_train: int = 85
    img_len: int = 256
    num_buckets: int = 8
    rendered_spps: tuple[int,...] = (8, 16, 64, 256)
    reference_spp: int = 2048
    seed: int = 42
    scene_config: SceneFileNameConfig = field(default_factory = SceneFileNameConfig)
    num_iters: int = 20000
    learning_rate: float = 3e-4
    batch_size: int = 16


class TrainValSplit(NamedTuple):
    train: list[Path]
    val: list[Path]


def nll_loss(dirty: torch.Tensor, clean: torch.Tensor, L: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # pred and gt are both (H, W, 3), L is (H, W, 3, 3)
    eps = (clean - dirty).unsqueeze(-1) #shape (H, W, 3, 1)
    maha_error = torch.sum((L.transpose(-1, -2) @ eps).square(), dim = (-2, -1))
    log_dets = 2*torch.log(torch.diagonal(L, dim1 = -2, dim2 = -1)).sum(dim = -1)
    error = 0.5 * (maha_error - log_dets)
    return error[mask].mean()


def split_scenes(scene_names: list[Path], num_train: int) -> TrainValSplit:
    scene_names.sort()
    random.shuffle(scene_names)
    return TrainValSplit(scene_names[:num_train], scene_names[num_train:])


def parse_scene(path: Path, reference_spp: int, rendered_spps: tuple[int,...], config: SceneFileNameConfig) -> Scene:
    buckets = {}
    ref_path = path / config.ref_pattern
    extra_path = path / config.extra_pattern
    if not ref_path.exists() or not extra_path.exists():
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
        aux = np.load(extra_path)
    )
    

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
    
    if "out" in cfg:
        cfg["out"] = Path(cfg["out"])

    if "rendered_spps" in cfg:
        cfg["rendered_spps"] = tuple(cfg["rendered_spps"])

    a = Args(**cfg)
    if not isinstance(a.scene_config, SceneFileNameConfig):
        a.scene_config = SceneFileNameConfig(**a.scene_config)

    a.out.mkdir(parents = True, exist_ok = True)

    if(a.img_len <= 0):
        raise ValueError("Image length must be positive.")

    if(a.num_train >= a.num_scenes):
        raise ValueError("Number of validation scenes must be positive.")

    if(a.num_iters % a.batch_size):
        raise ValueError("Batch size must divide number of iterations.")
    
    random.seed(a.seed)
    torch.manual_seed(a.seed)


    scene_paths = [p for p in a.scenes.iterdir() if p.is_dir()]
    assert len(scene_paths) == a.num_scenes, "Number of scenes argument must match number of scene folders."
    tv_path_split = split_scenes(scene_paths, a.num_train)
    with open(a.out / "splits.json", "w") as f:
        json.dump({"train": [str(p) for p in tv_path_split.train], "val": [str(p) for p in tv_path_split.val]}, f)


    train = TrainDataset( \
                [parse_scene(p, a.reference_spp, a.rendered_spps, a.scene_config) for p in tv_path_split.train], \
                a.seed, \
                a.num_buckets, \
                a.img_len, \
            )
    val = TestDataset([parse_scene(p, a.reference_spp, a.rendered_spps, a.scene_config) for p in tv_path_split.val])  
    train_loader = DataLoader(train, a.batch_size, shuffle = True, num_workers = 2, pin_memory = True)
    val_loader = DataLoader(val, a.batch_size, shuffle = False, num_workers = 2, pin_memory = True)

    num_epochs = a.num_iters//len(train_loader)
    network = InformationNetwork().to(device)
    optim = torch.optim.AdamW(network.parameters(), lr = a.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, num_epochs * len(train_loader))
    writer = SummaryWriter(a.out)
    best_val_loss = float('inf')


    for epoch in range(1, num_epochs + 1):
        total_train_loss = 0.0
        train.add_epoch()
        for batch in train_loader:
            img, ref_scaled, img_scaled = batch["img"].to(device), batch["ref_scaled"].to(device), batch["img_scaled"].to(device)
            output = network(img)
            mask = (img_scaled.amax(-1) > 0) | (ref_scaled.amax(-1) > 0)  
            loss = nll_loss(img_scaled, ref_scaled, output, mask)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optim.step()
            scheduler.step()
            total_train_loss += loss.item()

        writer.add_scalar("training/loss", total_train_loss/len(train_loader), epoch)
        
        with torch.no_grad():
            network.eval()
            total_val_loss = 0.0
            for batch in val_loader:
                img, ref_scaled, img_scaled = batch["img"].to(device), batch["ref_scaled"].to(device), batch["img_scaled"].to(device)
                output = network(img)
                mask = (img_scaled.amax(-1) > 0) | (ref_scaled.amax(-1) > 0)  
                loss = nll_loss(img_scaled, ref_scaled, output, mask)
                total_val_loss += loss.item()
            network.train()
            avg_val_loss = total_val_loss/len(val_loader)
            print(f"Epoch: {epoch}/{num_epochs}, training loss: {total_train_loss/len(train_loader)}, validation loss: {avg_val_loss}")
            torch.save(network.state_dict(), a.out / "latest_ckpt.pt")
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(network.state_dict(), a.out / "best_ckpt.pt")



if __name__ == "__main__":
    main()










