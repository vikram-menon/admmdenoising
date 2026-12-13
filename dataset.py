import torch
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass

@dataclass
class Scene:
    name: str
    buckets: dict[int, npt.NDArray]
    reference: tuple[int, npt.NDArray]
    extra: npt.NDArray