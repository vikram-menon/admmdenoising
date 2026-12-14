"""Reference-free W construction. The native RGB rules take only y and its matching O."""

from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from admmdenoising.core.weights import LUMA, _scaled_score, penalty_map
from admmdenoising.studies.input_preprocessing.methods import luminance_statistics
from admmdenoising.studies.intermediate_training.data import check, digest
from admmdenoising.studies.pooled_variance.maps import Maps, flat_pool
from admmdenoising.studies.sample_statistics.maps import rank_match, verify

from .design import CFG, HIST, IMAGE, NATIVE, PLACED


def image_scores(y, direct, only_r=False):
    """Derive candidate map features from noisy RGB and a direct prediction.

    R is the absolute luminance change relative to the noisy brightness. A floor protects dark
    pixels. The optional neighborhood and gradient features come from the noisy frame alone,
    so none of these rules needs individual rays or surface guides.
    """
    light = np.maximum(y.astype(float) @ LUMA, 0.0)
    absolute = np.abs(light - direct.astype(float) @ LUMA)
    rel = absolute / np.maximum(light, 0.01)
    if only_r:
        return {"R": rel}
    p = np.pad(light, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) / 2
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) / 2
    return dict(
        brightness=light,
        variance=np.maximum(flat_pool(light**2) - flat_pool(light) ** 2, 0),
        gradient=np.sqrt(gx**2 + gy**2),
        absolute=absolute,
        R=rel,
    )


def image_weights(y, direct, only_r=False):
    """Center each image-derived penalty at 0.5 with strength 0.9."""
    return {
        k: penalty_map(_scaled_score(v), 0.5, 0.9)
        for k, v in image_scores(y, direct, only_r).items()
    }


def flat_score(samples):
    """Normalize the unguided local standard error by pixel brightness."""
    lum, mean, _ = luminance_statistics(samples, 0.01)
    variance = lum.var(0, dtype=float, ddof=1) / len(lum)
    return np.sqrt(flat_pool(variance)) / np.maximum(mean, 0.01)


def arrange(m, pooled, name):
    """Reposition the pooled penalty while preserving its value distribution."""
    check(name in PLACED, name)
    if name.startswith("shuffle-"):
        return m.weight("pool-shuffled", 0.5, 0.9, int(name.split("-")[1]))
    if name.startswith("shift-"):
        return np.roll(pooled, tuple(map(int, name.split("-")[1:])), axis=(0, 1))
    if name == "flip":
        return np.ascontiguousarray(pooled[:, ::-1])
    rng = np.random.Generator(np.random.PCG64(int(name.split("-")[1])))
    # Smooth a periodic random field to obtain spatial structure unrelated to the scene. Rank
    # matching then restores the donor histogram.
    field = gaussian_filter(
        rng.standard_normal(pooled.shape, dtype=np.float64), 8, mode="wrap", truncate=4
    )
    return rank_match(pooled, field, reverse=False, seed=12026)


def condition(m, g):
    """Fingerprint conditioning after expanding scalar values over the frame."""
    c = m.conditioning(g, 15)[0]
    return c, digest(np.broadcast_to(np.asarray(c, dtype="f"), m.fire.shape))


def describe(w, pooled, name, score, seconds):
    """Validate placement invariants and record spatial and sorted weight digests."""
    matched = name in HIST
    verify(w, 0.5, pooled if matched else None)
    check(w.shape == pooled.shape and w.min() > 0 and abs(w.mean(dtype=float) - 0.5) < 1e-6, name)
    wh, ph = digest(np.sort(w, axis=None)), digest(np.sort(pooled, axis=None))
    check(not matched or wh == ph, "Histogram changed")
    a = w.astype(float)
    item = name.split("-")
    roll = item[0] == "shift"
    return dict(
        w_sha256=digest(w),
        sorted_sha256=wh,
        donor_sha256=digest(pooled),
        donor_sorted_sha256=ph,
        histogram_required=matched,
        histogram_equal=(wh == ph),
        invariant=bool(np.array_equal(w, pooled)),
        constant=bool(np.ptp(w) == 0),
        all_tied=None if score is None else bool(np.ptp(score) == 0),
        score_sha256=digest(score) if score is not None else None,
        variant=name,
        replicate=int(item[1]) if item[0] in ("shuffle", "smooth") else None,
        dy=int(item[1]) if roll else None,
        dx=int(item[2]) if roll else None,
        tie_seed=12026 if item[0] in ("rank", "smooth") else None,
        w_mean=float(a.mean()),
        w_min=float(a.min()),
        w_max=float(a.max()),
        w_sd=float(a.std()),
        horizontal=float(np.abs(np.diff(a, axis=1)).mean()),
        vertical=float(np.abs(np.diff(a, axis=0)).mean()),
        w_build_s=seconds,
    )


class Observation:
    """One native pooled donor for all paired models and realizations in a block."""

    def __init__(self, bundle, roles):
        """Build the common pooled donor and cache maps independent of the fitted model."""
        t = perf_counter()
        self.m = Maps(bundle)
        self.y = bundle["beauty"]
        self.p = self.m.weight("pooled", 0.5, 0.9)
        self.build_s = perf_counter() - t
        self.fixed = {}
        self.flat = None
        names = {k for ks in roles.values() for k in ks}
        if "flat" in names:
            self.flat = flat_score(bundle["samples"])
            check(np.array_equal(_scaled_score(self.flat), self.m.flat), "Flat must ignore guides")
        for k in sorted(names):
            t = perf_counter()
            if k in PLACED:
                w = arrange(self.m, self.p, k)
            elif k in ("S", "F", "P", "flat"):
                w = (
                    self.p
                    if k == "P"
                    else self.m.weight(
                        {"S": "scalar", "F": "firefly", "flat": "flat"}[k],
                        0.5,
                        0 if k == "S" else 0.9,
                    )
                )
            else:
                continue
            s = {"flat": self.flat, "P": self.m.raw}.get(k)
            self.fixed[k] = (w, describe(w, self.p, k, s, perf_counter() - t))

    def weights(self, names, direct):
        """Yield the requested controls using one common pooled donor."""
        scores = {}
        # Residual scores depend on the direct prediction and must be recomputed for each fitted
        # network, unlike shifts of the shared donor.
        if "R" in names:
            t = perf_counter()
            scores = image_scores(self.y, direct, only_r="brightness" not in names)
            score_s = perf_counter() - t
            if "flat" in names:
                scores["flat"] = self.flat
        for k in names:
            if k == "O":
                continue
            if k in self.fixed:
                yield (k, *self.fixed[k])
                continue
            t = perf_counter()
            if k.startswith("rank-"):
                score = scores[k[5:]]
                w = rank_match(self.p, score, reverse=False, seed=12026)
            else:
                check(k in IMAGE, k)
                score = scores[k]
                w = penalty_map(_scaled_score(score), 0.5, 0.9)
            yield (
                k,
                w,
                dict(
                    describe(w, self.p, k, score, perf_counter() - t), rgb_scores_shared_s=score_s
                ),
            )
