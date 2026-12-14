"""Low-spp E04 estimators and fixed comparison design. No reference inputs."""

from itertools import product

import numpy as np
from scipy.ndimage import median_filter

from admmdenoising.baselines.development import timed
from admmdenoising.core.weights import LUMA, _pool, _scaled_score, luminance_statistics

MODELS = ("oidn", "1k-spatial")
PREFIX = {"oidn": "oidn", "1k-spatial": "spatial", "none": "alone"}


def grid(config, spp):
    """Enumerate only preprocessing configurations supported at this sample count."""
    for c in config["clamp"]:
        yield f"clamp-{c}", "clamp", c
    for beta in config["attenuation"]:
        yield f"attenuate-{beta:g}", "attenuate", beta
    for w, c in product(config["windows"], config["neighborhood_caps"]):
        yield f"median-{w}x{w}-{c}", "median", [w, c]
    for groups in config["fixed_groups"][str(spp)]:
        yield f"fixed-{groups}", "fixed", groups
    m = config["adaptive"]["groups"]
    yield f"gmon-{m}", "gmon", m


def design(config, spp):
    """The fixed 8-group diagnostic is the sole method without both budgets."""

    def entry(model, tag, solver, k, rho=None, alpha=None, *, family="", prep="", old=""):
        """Assign a stable method key and record its preprocessing and solver settings."""
        return dict(
            method=PREFIX[model] + "-" + tag if tag != "raw" else tag,
            model=model,
            solver=solver,
            step=k,
            rho=rho,
            alpha=alpha,
            preprocessing=prep,
            prep_family=family,
            e03_setting=old,
        )

    yield entry("none", "raw", "raw", 0)
    for name, family, _ in grid(config, spp):
        yield entry("none", name, "preprocess", 0, family=family, prep=name)
    for model in MODELS:
        controls = config["controls"][model]
        yield entry(model, "direct", "direct", 1, old=f"{PREFIX[model]}-{controls['short'][0]}")
        for name, family, _ in grid(config, spp):
            yield entry(model, name, "single", 1, family=family, prep=name)
        for label in ("short", "eight", "historical", "minimum"):
            if label not in controls:
                continue
            k, rho = controls[label]
            old = f"{PREFIX[model]}-{k}" if label in ("short", "eight") else ""
            for solver in ("scalar", "firefly", "pooled-relative"):
                if solver == "pooled-relative" and (not old or model != "1k-spatial"):
                    continue
                yield entry(
                    model,
                    f"{label}-{solver}",
                    solver,
                    k,
                    rho,
                    0 if solver == "scalar" else 0.9,
                    old=old,
                )
        k, rho, alpha = controls["weaker"]
        yield entry(model, "weaker-firefly", "firefly", k, rho, alpha)
        for k in sorted({v[0] for v in controls.values()}):
            yield entry(model, f"repeat-{k}", "repeat", k)
        for rho in sorted({v[1] for v in controls.values()}):
            yield entry(model, f"blend-{rho:g}", "blend", 1, rho, 0.9)


def pooled_score(bundle, lum, mean, floor):
    """Measure the cost of estimating and pooling sample variance separately."""
    variance, var_time = timed(lambda: lum.var(axis=0, ddof=1, dtype=np.float64) / len(lum))
    pooled, pool_time = timed(
        lambda: _pool(variance, bundle["normal"], bundle["depth"], bundle["albedo"])
    )
    score, scale_time = timed(lambda: _scaled_score(np.sqrt(pooled) / np.maximum(mean, floor)))
    return score, dict(variance_s=var_time, pooling_s=pool_time, pooled_scale_s=scale_time)


def cap_rgb(image, lum, cap):
    """Scale all three channels together to cap luminance without changing hue."""
    return image * np.minimum(1.0, cap / np.maximum(lum, 1e-12))[..., None]


def sample_clamp(samples, c, floor):
    """Bound each ray using the mean of the remaining rays at that pixel."""
    lum = samples @ LUMA
    # Leaving the current ray out prevents a single bright sample from raising its own cap.
    others = (lum.sum(axis=0, dtype=float) - lum) / (len(samples) - 1)
    return cap_rgb(samples, lum, c * np.maximum(others, floor)).mean(axis=0)


def attenuate(samples, y, lum, fire, beta):
    """Blend toward the mean without the brightest sample in proportion to dominance."""
    largest = np.take_along_axis(samples, lum.argmax(axis=0)[None, ..., None], axis=0)[0]
    rest = (samples.sum(axis=0, dtype=float) - largest) / (len(samples) - 1)
    return y + (beta * fire)[..., None] * (rest - y)


def neighborhood(y, width, c, floor):
    """Limit extreme luminance relative to the local median."""
    lum = y @ LUMA
    middle = median_filter(lum, size=width, mode="nearest")
    return cap_rgb(y, lum.astype(float), c * np.maximum(middle.astype(float), floor))


def fixed_median(samples, groups, seed):
    """Compute a median of group means after a deterministic shuffle."""
    n = len(samples)
    if groups % 2 or n % groups:
        raise ValueError("Fixed median needs an even number of equal groups")
    order = np.random.default_rng(seed).permutation(n)
    means = (
        samples[order].reshape(groups, n // groups, *samples.shape[1:]).mean(axis=1, dtype=float)
    )
    # Rank groups by luminance and take all RGB channels from
    # the same two groups to preserve color relationships.
    rank = np.argsort(means @ LUMA, axis=0, kind="stable")
    mid = rank[groups // 2 - 1 : groups // 2 + 1]
    return np.take_along_axis(means, mid[..., None], axis=0).mean(axis=0)


def adaptive_gmon(samples, groups):
    """EGSR 2021 G-MoN (4, 6). The scalar estimator is applied to each RGB channel."""
    if not 1 <= groups <= len(samples) or np.min(samples) < 0:
        raise ValueError("Require nonempty groups and nonnegative radiance")
    means = np.stack([samples[j::groups].mean(axis=0, dtype=float) for j in range(groups)])
    means.sort(axis=0)
    # Collect the two terms in eq. 4 over a common denominator.
    i = np.arange(groups).reshape((-1,) + (1,) * (means.ndim - 1))
    numerator = ((2 * i + 1 - groups) * means).sum(axis=0)
    denominator = groups * means.sum(axis=0)
    gini = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    # A larger Gini coefficient indicates more unequal group means. Remove the same number from
    # both tails independently in each color channel.
    trim = np.floor(np.maximum(gini, 0) * (groups // 2)).astype(int)
    keep = (i >= trim) & (i < groups - trim)
    estimate = np.sum(means, where=keep, axis=0) / (groups - 2 * trim)
    return estimate, gini, trim


def preprocess(config, spec, samples, y, lum, fire):
    """Dispatch one configured low-sample estimator and return contiguous float32 RGB."""
    _, family, value = spec
    floor = config["floor"]
    if family == "clamp":
        result = sample_clamp(samples, value, floor)
    elif family == "attenuate":
        result = attenuate(samples, y, lum, fire, value)
    elif family == "median":
        result = neighborhood(y, *value, floor)
    elif family == "fixed":
        result = fixed_median(samples, value, config["permutation_seed"])
    elif family == "gmon":
        result = adaptive_gmon(samples, value)[0]
    else:
        raise ValueError(family)
    return np.ascontiguousarray(result, dtype=np.float32)
