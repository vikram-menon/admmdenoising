"""Estimate fixed per-pixel penalties from the same samples as the observation."""

import numpy as np

MAPS = ("variance", "firefly", "pooled-relative", "variance-firefly")
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _pool(values, normal, depth, albedo):
    """Average variance over a 5 by 5 window, excluding neighbors across surface boundaries."""
    radius = 2
    height, width = values.shape
    padded_values = np.pad(values, radius, mode="edge")
    padded_normal = np.pad(normal, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    padded_albedo = np.pad(albedo, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    padded_depth = np.pad(depth, radius, mode="edge")
    total = np.zeros_like(values)
    count = np.zeros_like(values)
    for row in range(2 * radius + 1):
        for column in range(2 * radius + 1):
            region = np.s_[row : row + height, column : column + width]
            # Avoid borrowing evidence across changes in geometry or material.
            same_surface = (
                (np.linalg.norm(normal - padded_normal[region], axis=-1) <= 0.25)
                & (np.abs(depth - padded_depth[region]) <= 0.05 * depth)
                & (np.linalg.norm(albedo - padded_albedo[region], axis=-1) <= 0.1)
            )
            total += np.where(same_surface, padded_values[region], 0)
            count += same_surface
    return total / count


def _scaled_score(score):
    """Clip at the positive 90th percentile and scale to the unit interval."""
    positive = score[score > 0]
    if positive.size == 0:
        return np.zeros_like(score)
    upper = np.quantile(positive, 0.9)
    return np.minimum(score / upper, 1)


def luminance_statistics(samples, floor):
    """Return per-sample luminance, mean and scaled excess contribution of the brightest ray."""
    lum = samples @ LUMA
    mean = lum.mean(axis=0, dtype=np.float64)
    # Floor the total light in dark pixels. Equal contributions give a share of 1 / spp, so only
    # the excess above that baseline counts as dominance.
    share = lum.max(axis=0) / np.maximum(mean * len(lum), floor * len(lum))
    return lum, mean, _scaled_score(np.maximum(share - 1 / len(lum), 0))


def sample_scores(samples, normal, depth, albedo, brightness_floor):
    """Estimate four bounded uncertainty scores from a single noisy render.

    The sample array has shape (rays, height, width, 3). Averaging its first axis gives the
    observed RGB image. Each score has one value per pixel.

    Variance measures uncertainty in the mean. Dominance measures how much one bright ray
    contributes. Pooling borrows variance from nearby compatible surfaces before dividing by
    brightness. The last score averages the scaled variance and dominance fields.
    """
    spp = len(samples)
    if spp < 2 or brightness_floor <= 0:
        raise ValueError("At least two samples and a positive brightness floor are required")
    sample_luma, mean, firefly = luminance_statistics(samples, brightness_floor)
    # Dividing the sample variance by spp estimates uncertainty in the rendered mean.
    variance = sample_luma.var(axis=0, ddof=1, dtype=np.float64) / spp
    pooled_error = np.sqrt(_pool(variance, normal, depth, albedo))
    relative = pooled_error / np.maximum(mean, brightness_floor)
    variance, relative = map(_scaled_score, (variance, relative))
    return dict(zip(MAPS, (variance, firefly, relative, (variance + firefly) / 2), strict=True))


def penalty_map(score, rho, strength):
    """Center at rho and bound the penalty by rho times 1 plus or minus strength."""
    if not np.isfinite(rho) or rho <= 0 or not 0 <= strength < 1:
        raise ValueError("Expected positive rho and strength in [0, 1)")
    if not np.isfinite(score).all() or np.any(score < 0) or np.any(score > 1):
        raise ValueError("Expected finite scores in [0, 1]")
    # Subtract the frame mean so a change in spatial contrast leaves the average penalty at rho.
    return np.asarray(rho * (1 + strength * (score - score.mean())), dtype=np.float32)


def shuffle_map(weight, seed):
    """Preserve the entire weight distribution while removing spatial placement."""
    return np.random.default_rng(seed).permutation(weight.ravel()).reshape(weight.shape)


def confidence_blend(raw, denoised, weight):
    """Apply the same local weighting as the data update without iteration."""
    return raw + (denoised - raw) * (weight / (1 + weight))[..., None]
