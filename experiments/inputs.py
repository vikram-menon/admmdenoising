"""Shared readers for independent radiance references."""

import numpy as np


def target(folder):
    """Average independent HDR references in double precision."""
    frames = []
    for path in sorted(folder.glob("reference-*.npz")):
        with np.load(path) as archive:
            frames.append(archive["beauty"].astype(float))
    if len(frames) != 2:
        raise ValueError(f"Expected two reference frames in {folder}")
    return np.mean(frames, axis=0)
