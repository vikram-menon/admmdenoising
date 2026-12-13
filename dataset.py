import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from common import Scene



class TrainDataset(Dataset):
    def __init__(self, scenes: list[Scene], base_seed: int, num_buckets: int = 8, scene_size: int = 256, crop_size: int = 128, length: int = 8000):
        assert len(scenes) > 0, "Scenes list cannot be empty."
        self.scenes = scenes
        self.scene_size = scene_size
        self.crop_size = crop_size
        self.spps = list(self.scenes[0].buckets.keys())
        self.length = length
        self.num_buckets = num_buckets
        self.base_seed = base_seed
        self.epoch = 0

    def __len__(self):
        return self.length

    def add_epoch(self):
        self.epoch += 1

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx)

        scene = self.scenes[rng.integers(0, len(self.scenes))]
        spp = rng.choice(self.spps)

        selected_renders_mask = (rng.random(self.num_buckets) < 0.5)
        if not selected_renders_mask.any():
            selected_renders_mask[rng.integers(0, self.num_buckets)] = True

        _, reference = scene.reference
        crop_ub = self.scene_size - self.crop_size + 1
        x, y = tuple(rng.integers(low=0, high=crop_ub, size=2))

        crop = scene.buckets[spp][selected_renders_mask, x:x + self.crop_size, y:y + self.crop_size, :].mean(axis = 0)
        ref_crop = reference[x:x + self.crop_size, y:y + self.crop_size, :]

        num_rots, flip = int(rng.integers(low=0, high=4)) - 2, rng.choice([True, False])
        train_img_linear = np.rot90(crop, num_rots)
        ref_img = np.rot90(ref_crop, num_rots)
        if flip:
            train_img_linear = np.flip(train_img_linear, axis=0)
            ref_img = np.flip(ref_img, axis=0)

        train_img_linear = np.ascontiguousarray(train_img_linear.transpose(2, 0, 1))
        ref_img = np.ascontiguousarray(ref_img.transpose(2, 0, 1))

        norm = 1 + train_img_linear.mean(axis = 0)
        expected_spp = int(selected_renders_mask.sum() * (spp/8))
        var = np.log2(expected_spp)/8
        var_feature = np.full((1, *train_img_linear.shape[1:]), var, dtype = np.float32)
        train_img = np.concatenate([np.log1p(train_img_linear), var_feature])
        return {
            "img": torch.from_numpy(train_img),
            "ref_scaled": torch.from_numpy(ref_img / norm),
            "img_scaled": torch.from_numpy(train_img_linear / norm)
        }

class TestDataset(Dataset):
    def __init__(self, scenes: list[Scene], length: int = 8000):
        assert len(scenes) > 0, "Scenes list cannot be empty."
        self.scenes = scenes
        self.spps = sorted(self.scenes[0].buckets.keys())
        self.epoch = 0

    def __len__(self):
        return len(self.spps) * len(self.scenes)

    def __getitem__(self, idx: int):
        scene_idx = idx // len(self.spps)
        spp_idx = idx % len(self.spps)
        spp = self.spps[spp_idx]
        scene = self.scenes[scene_idx]
        test_img_linear = np.ascontiguousarray(scene.buckets[spp].mean(axis = 0).transpose(2, 0, 1))
        _, ref_img = scene.reference
        ref_img = np.ascontiguousarray(ref_img.transpose(2, 0, 1))
        norm = 1 + test_img_linear.mean(axis=0)

        var = np.log2(spp) / 8
        var_feature = np.full((1, *test_img_linear.shape[1:]), var, dtype = np.float32)
        test_img = np.concat([np.log1p(test_img_linear), var_feature])
        return {
            "name": scene.name,
            "spp": spp,
            "norm": torch.from_numpy(norm),
            "img": torch.from_numpy(test_img),
            "ref": torch.from_numpy(ref_img),
            "img_scaled": torch.from_numpy(test_img_linear / norm), 
            "ref_scaled": torch.from_numpy(ref_img / norm)
        }
