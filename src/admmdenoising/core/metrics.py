"""Evaluate denoised images in linear HDR using fixed region definitions."""

import numpy as np

from .weights import LUMA


def rms(value):
    """Reduce the linear residual to a single root mean square."""
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


class HDRMetrics:
    """Hold region membership fixed across methods evaluated on one observation."""

    def __init__(self, reference, samples, config):
        """Derive brightness regions from the reference and variance from the noisy samples."""
        self.reference = reference
        self.luma = reference @ LUMA
        self.dim = self.luma <= np.quantile(self.luma, config["dim_quantile"])
        self.highlight = self.luma >= np.quantile(self.luma, config["highlight_quantile"])
        variance = (samples @ LUMA).var(axis=0, ddof=1, dtype=np.float64)
        # Compute the variance cutoff within the dim region so highlights cannot move it.
        self.dim_low_variance = self.dim & (
            variance <= np.quantile(variance[self.dim], config["low_variance_quantile"])
        )
        self.outlier_threshold = np.maximum(
            config["outlier_absolute_threshold"], self.luma * config["outlier_relative_threshold"]
        )

    def measure(self, image):
        """Compare the prediction to the fixed reference using the same masks as the noisy input."""
        if image.shape != self.reference.shape or not np.isfinite(image).all():
            raise ValueError("Expected a finite prediction in reference coordinates")
        error = image.astype(np.float64) - self.reference
        luma_error = error @ LUMA
        return {
            "rgb_rmse": rms(error),
            "luminance_rmse": rms(luma_error),
            "dim_bias": float(luma_error[self.dim].mean()),
            "dim_rmse": rms(luma_error[self.dim]),
            "dim_low_variance_bias": float(luma_error[self.dim_low_variance].mean()),
            "dim_low_variance_rmse": rms(luma_error[self.dim_low_variance]),
            "bright_outliers": int(np.count_nonzero(luma_error > self.outlier_threshold)),
            "highlight_bias": float(luma_error[self.highlight].mean()),
            "highlight_rmse": rms(luma_error[self.highlight]),
        }
