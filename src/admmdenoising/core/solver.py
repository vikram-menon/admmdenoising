"""Fixed-penalty plug-and-play ADMM for a linear HDR observation."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Iteration:
    primal_rms: float
    dual_rms: float
    x_change_rms: float
    z_change_rms: float
    u_change_rms: float


@dataclass(frozen=True)
class Solution:
    image: np.ndarray
    history: tuple[Iteration, ...]


def _rms(value):
    """Accumulate squared differences in float64 before taking their root mean."""
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def data_update(y, weight, z, u, denominator):
    """Minimize the quadratic data term for a fixed scaled dual and RGB-shared weight."""
    return (y + weight * (z - u)) / denominator


def solve(observation, penalty, denoise: Callable, iterations, *, observe_input=None):
    """Return the final denoised iterate and diagnostics for every update.

    The denoiser receives x + u in linear HDR. Bind any conditioning and guides
    in the caller so the same denoiser can be used with either penalty.
    """
    y = np.asarray(observation, dtype=np.float32)
    if y.ndim != 3 or y.shape[-1] != 3 or not y.size or not np.isfinite(y).all():
        raise ValueError("Expected a finite, nonempty H x W x 3 observation")
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError("Expected a positive integer iteration count")

    weight = np.array(penalty, dtype=np.float32, copy=True)
    if weight.ndim == 2 and weight.shape == y.shape[:2]:
        weight = weight[..., None]
    elif weight.ndim != 0:
        raise ValueError("Penalty must be scalar or have one value per pixel")
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("Penalty must be finite and strictly positive")

    denominator = np.float32(1) + weight
    x = z = y
    u = np.zeros_like(y)
    history = []
    for step in range(iterations):
        # The same penalty is used at every step and is shared across RGB.
        next_x = data_update(y, weight, z, u, denominator)
        denoiser_input = next_x + u
        if not np.isfinite(denoiser_input).all():
            raise FloatingPointError(f"Nonfinite denoiser input at iteration {step + 1}")
        if observe_input is not None:
            observe_input(step + 1, denoiser_input.copy())
        next_z = np.array(denoise(denoiser_input), dtype=np.float32, copy=True)
        if next_z.shape != y.shape or not np.isfinite(next_z).all():
            raise ValueError(f"Invalid denoiser output at iteration {step + 1}")
        primal = next_x - next_z
        next_u = u + primal
        if not np.isfinite(next_u).all():
            raise FloatingPointError(f"Nonfinite dual iterate at iteration {step + 1}")
        z_change = next_z.astype(np.float64) - z
        history.append(
            Iteration(
                _rms(primal),
                _rms(weight * z_change),
                _rms(next_x.astype(np.float64) - x),
                _rms(z_change),
                _rms(primal),
            )
        )
        x, z, u = next_x, next_z, next_u
    return Solution(z, tuple(history))
