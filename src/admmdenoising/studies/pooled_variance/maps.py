"""E05 solver ablations. Only the fixed low-spp observation may enter here."""

from time import perf_counter

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.core.weights import (
    _pool,
    _scaled_score,
    luminance_statistics,
    penalty_map,
    shuffle_map,
)
from admmdenoising.models.ffdnet import spatial_sigma
from admmdenoising.studies.sample_statistics.engine import digest
from admmdenoising.studies.sample_statistics.maps import rank_match, verify


def flat_pool(values):
    """Average a replicated-edge 5 by 5 window with no surface rejection."""
    padded = np.pad(values, 2, mode="edge")
    h, w = values.shape
    total = np.zeros_like(values)
    for i in range(5):
        for j in range(5):
            total += padded[i : i + h, j : j + w]
    return total / 25


class Maps:
    def __init__(self, bundle, need_pool=True):
        """Cache luminance statistics and optionally both guided and flat variance estimates."""
        self.times = {}
        (lum, mean, self.fire), self.times["dominance"] = timed(
            lambda: luminance_statistics(bundle["samples"], 0.01)
        )
        self.raw = self.pooled = self.flat = None
        if need_pool:
            var, self.times["variance"] = timed(lambda: lum.var(0, dtype=float, ddof=1) / len(lum))
            for k in ("pooled", "flat"):
                pooled, self.times[k] = timed(
                    lambda: (
                        flat_pool(var)
                        if k == "flat"
                        else _pool(var, bundle["normal"], bundle["depth"], bundle["albedo"])
                    )
                )
                start = perf_counter()
                score = np.sqrt(pooled) / np.maximum(mean, 0.01)
                if k == "pooled":
                    self.raw = score
                setattr(self, k, _scaled_score(score))
                self.times[k + "_scale"] = perf_counter() - start
        self.C = {}

    def conditioning(self, mode, sigma):
        """Cache the FFDNet noise input independently of the solver penalty."""
        if mode == "guides":
            return None, 0.0
        if mode == "uniform":
            return sigma / 255, 0.0
        if sigma not in self.C:
            self.C[sigma] = timed(
                lambda: spatial_sigma(penalty_map(self.fire, 1.0, 0.9), 1.0, sigma / 255)
            )
        return self.C[sigma]

    def weight(self, solver, rho, alpha, seed=None):
        """Center the selected statistic at rho and optionally rearrange its histogram."""
        if solver == "scalar":
            w = np.full(self.fire.shape, rho, "f")
        elif solver in ("firefly", "blend", "fire-shuffled", "histogram"):
            w = penalty_map(self.fire, rho, alpha)
        elif solver in ("pooled", "pool-shuffled", "flat"):
            w = penalty_map(self.flat if solver == "flat" else self.pooled, rho, alpha)
        else:
            raise ValueError(solver)
        donor = None
        if solver in ("fire-shuffled", "pool-shuffled", "histogram"):
            donor = w
            if solver == "histogram":
                assert seed == 12026
                w = rank_match(w, self.raw, seed=seed)
            else:
                w = shuffle_map(w, seed)
        verify(w, rho, donor)
        assert np.isfinite(w).all() and w.min() > 0
        return w

    def charges(self, solver, mode):
        """Count only the map preparation stages used by this configuration."""
        keys = set()
        if mode == "spatial" or solver in ("firefly", "fire-shuffled", "blend", "histogram"):
            keys.add("dominance")
        if solver in ("pooled", "pool-shuffled", "histogram", "flat"):
            k = "flat" if solver == "flat" else "pooled"
            keys.update(("variance", k, k + "_scale"))
        return {
            k + "_s": self.times.get(k, 0.0) if k in keys else 0.0
            for k in ("dominance", "variance", "pooled", "pooled_scale", "flat", "flat_scale")
        }
