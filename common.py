from dataclasses import dataclass
import numpy as np
import numpy.typing as npt
import torch


@dataclass
class Scene:
    name: str
    buckets: dict[int, npt.NDArray]
    reference: tuple[int, npt.NDArray]
    extra: npt.NDArray


def create_features_dataset(img_linear: npt.NDArray, spp: float) -> npt.NDArray:
    var = np.log2(spp) / 8
    var_feature = np.full((1, *img_linear.shape[1:]), var, dtype = np.float32)
    return np.concatenate([np.log1p(img_linear), var_feature])


def create_features(img_linear: npt.NDArray, spp: float) -> npt.NDArray:
    return create_features_dataset(np.ascontiguousarray(img_linear.transpose(2, 0, 1)), spp)
