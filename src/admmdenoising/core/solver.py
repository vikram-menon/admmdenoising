"""Fixed-penalty plug-and-play ADMM for a linear HDR observation."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Iteration:
    """Record RMS residuals and changes in the data, denoised and scaled dual variables."""

    primal_rms: float
    dual_rms: float
    x_change_rms: float
    z_change_rms: float
    u_change_rms: float


@dataclass(frozen=True)
class Solution:
    """Pair the final denoiser output with diagnostics in update order."""

    image: np.ndarray
    history: tuple[Iteration, ...]


def _rms(value):
    """Accumulate squared differences in float64 before taking their root mean."""
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def data_update(y, weight, z, u, denominator):
    """Solve the quadratic data step independently at each pixel.

    The two terms penalize distance to the observation y and to the current consensus z - u.
    Their relative weights are 1 and weight. The caller caches their sum in denominator and
    broadcasts a single local weight across RGB.
    """
    return (y + weight * (z - u)) / denominator


def solve(observation, penalty, denoise: Callable, iterations, *, observe_input=None):
    """Return the final denoised iterate and a diagnostic record for every step.

    The observation is a linear HDR image of shape (height, width, 3). The penalty is either a
    positive scalar or a (height, width) array shared across color channels. The solver keeps
    it fixed for the entire trajectory.

    The denoiser receives x + u and must return finite RGB of the same shape. Bind noise
    levels and guides in the caller so they can stay fixed across penalties. The optional
    observer receives the one-based step number and a copy of that input.

    Always run the requested number of steps. The residuals describe the trajectory and do not
    trigger early stopping, so equal budgets use equal numbers of denoiser calls.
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

    # Cache the denominator once. Larger weights pull x closer to z - u and reduce the
    # contribution of the noisy observation.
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
        # Give training-data collectors a snapshot so they cannot alter the solver trajectory.
        if observe_input is not None:
            observe_input(step + 1, denoiser_input.copy())
        next_z = np.array(denoise(denoiser_input), dtype=np.float32, copy=True)
        if next_z.shape != y.shape or not np.isfinite(next_z).all():
            raise ValueError(f"Invalid denoiser output at iteration {step + 1}")
        # The scaled dual accumulates disagreement between the data and denoising steps. Its
        # increment is also the primal residual reported below.
        primal = next_x - next_z
        next_u = u + primal
        if not np.isfinite(next_u).all():
            raise FloatingPointError(f"Nonfinite dual iterate at iteration {step + 1}")
        # Scale the change in z pointwise before taking the RMS for the dual residual.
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
