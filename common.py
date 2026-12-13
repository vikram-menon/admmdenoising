from dataclasses import dataclass
import numpy.typing as npt


@dataclass
class Scene:
    name: str
    buckets: dict[int, npt.NDArray]
    reference: tuple[int, npt.NDArray]
    extra: npt.NDArray