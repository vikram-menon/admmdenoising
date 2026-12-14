"""Legacy cross-reference diagnostics. Never imported by the map estimators."""

import numpy as np

from admmdenoising.baselines.development import timed
from admmdenoising.core.weights import penalty_map, shuffle_map

from .maps import rank_match, rgb2, scale, verify


def oracle_maps(y, d, target, rho, fire, seeds):
    """Use target errors to construct diagnostic maps and their reversed and shuffled controls."""
    risk = np.sqrt(rgb2(y, target))
    # Only positive reductions in error count as local denoising advantage. This quantity needs the
    # target and cannot be used at inference.
    advantage = np.maximum(risk - np.sqrt(rgb2(d, target)), 0)
    data, maps = {}, {}
    for key, t in (("raw-error", risk), ("advantage", advantage)):
        s = scale(t)
        data["raw-" + key], data["score-" + key] = t, s
        w, sec = timed(lambda: penalty_map(s, rho, 0.9))
        verify(w, rho)
        maps[key] = (w, key, sec)
        for prefix, hist, reverse in (
            ("rank-", fire, False),
            ("reverse-", fire, True),
            ("reverse-native-", w, True),
        ):
            rank, sec = timed(lambda: rank_match(hist, t, reverse))
            verify(rank, rho, hist)
            maps[prefix + key] = (rank, key, sec)
        for seed in seeds:
            shuf, sec = timed(lambda: shuffle_map(w, seed))
            verify(shuf, rho, w)
            maps[f"{key}-shuffle-{seed}"] = (shuf, key, sec)
    return data, maps
