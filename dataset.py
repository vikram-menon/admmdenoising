from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset

from common import Scene, lin_to_net_input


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

        num_selected_renders = int(rng.integers(2, self.num_buckets + 1))
        selected_renders_mask = np.zeros(self.num_buckets, dtype = bool)
        selected_renders_mask[rng.choice(self.num_buckets, size = num_selected_renders, replace = False)] = True

        _, reference = scene.reference
        crop_ub = self.scene_size - self.crop_size + 1
        x, y = tuple(rng.integers(low=0, high=crop_ub, size=2))

        crop = scene.buckets[spp][selected_renders_mask, x:x + self.crop_size, y:y + self.crop_size, :]
        ref_crop = reference[x:x + self.crop_size, y:y + self.crop_size, :]

        #num_rots, flip = int(rng.integers(low=0, high=4)) - 2, rng.choice([True, False])
        #train_img_linear = np.rot90(crop, num_rots)
        #ref_img = np.rot90(ref_crop, num_rots)
        #if flip:
            #train_img_linear = np.flip(train_img_linear, axis=0)
            #ref_img = np.flip(ref_img, axis=0)
        train_img_linear = crop
        ref_img = ref_crop
        aux_crop = scene.aux[x:x + self.crop_size, y:y + self.crop_size, :]
        expected_spp = int(selected_renders_mask.sum() * (spp/self.num_buckets))
        train_img = lin_to_net_input(train_img_linear, aux_crop, expected_spp)

        mean = train_img_linear.mean(axis = 0)
        norm = (1 + mean.mean(axis = -1, keepdims = True)).astype(np.float32)
        assert norm.shape == (self.crop_size, self.crop_size, 1), norm.shape
        return {
            "img": train_img,
            "ref_scaled": torch.from_numpy(np.ascontiguousarray(ref_img / norm)).float(),
            "img_scaled": torch.from_numpy(np.ascontiguousarray(mean / norm)).float(),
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
        test_img_linear = scene.buckets[spp]
        _, ref_img = scene.reference
        norm = (1 + test_img_linear.mean(axis = 0, dtype = np.float32)).astype(np.float32)

        test_img = lin_to_net_input(test_img_linear, scene.aux, spp)
        return {
            "name": scene.name,
            "spp": spp,
            "norm": torch.from_numpy(norm).squeeze(-1),
            "img": test_img,
            "ref": torch.from_numpy(ref_img),
            "img_scaled": torch.from_numpy(np.ascontiguousarray(test_img_linear / norm)),
            "ref_scaled": torch.from_numpy(np.ascontiguousarray(ref_img / norm))
        }
