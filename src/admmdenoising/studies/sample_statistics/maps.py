"""Low-spp-only E03 estimators and auxiliary RGB-only OIDN filter."""

import warnings
from time import perf_counter

import numpy as np

from admmdenoising.baselines.development import make_scores, timed
from admmdenoising.core.weights import LUMA, _pool, penalty_map, shuffle_map
from admmdenoising.core.weights import _scaled_score as scale
from admmdenoising.models.ffdnet import FFDNetDenoiser, spatial_sigma
from admmdenoising.models.oidn import OIDNFilter

B, EPS = 0.01, 1e-12


def rgb2(x, y):
    """Return per-pixel squared error averaged across RGB channels."""
    return np.square(np.subtract(x, y, dtype=np.float64)).mean(-1)


def dominance(luma):
    """Subtract the expected share of one equally weighted sample from the brightest share."""
    n = len(luma)
    m = luma.mean(axis=0, dtype=np.float64)
    return np.maximum(0.0, luma.max(0) / np.maximum(n * m, n * B) - 1 / n)


def neighbors(normal, depth, albedo):
    """Yield valid center and neighbor coordinates without extending image edges."""
    z, n, a = (x.astype(np.float64) for x in (depth, normal, albedo))
    valid = np.isfinite(z) & (z > 0) & np.isfinite(n).all(-1) & np.isfinite(a).all(-1)
    h, w = z.shape
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if (not dx and not dy) or abs(dy) >= h or abs(dx) >= w:
                continue

            def region(i, j):
                """Clip the slice to the overlap of a shifted patch and its original."""
                return np.s_[max(0, -i) : min(h, h - i), max(0, -j) : min(w, w - j)]

            u, v = region(dy, dx), region(-dy, -dx)
            with np.errstate(invalid="ignore"):
                ok = (
                    valid[u]
                    & valid[v]
                    & (np.abs(z[u] - z[v]) <= 0.05 * z[u])
                    & (np.square(n[u] - n[v]).sum(-1) <= 0.25**2)
                    & (np.square(a[u] - a[v]).sum(-1) <= 0.1**2)
                )
            yield u, v, ok


def deficit(mean, normal, depth, albedo):
    """Measure relative darkness against at least four compatible neighbors."""
    stack = np.full((24, *mean.shape), np.nan)
    for i, (u, v, ok) in enumerate(neighbors(normal, depth, albedo)):
        stack[i][u] = np.where(ok, mean[v], np.nan)
    count = np.isfinite(stack).sum(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        median = np.where(count >= 4, np.nanmedian(stack, axis=0), 0.0)
    return np.maximum(0, median - mean) / np.maximum(median, B), count.astype(np.uint8), median


def concentration(luma):
    """Estimate effective sample size and error from nonnegative ray luminance."""
    l = np.maximum(luma, 0).astype(np.float64)
    n = len(l)
    a, b = l.sum(0), np.square(l).sum(0)
    mean = a / n
    var = l.var(axis=0)
    valid = b > 0
    ess = np.zeros_like(a)
    ess[valid] = 1 - np.clip(a[valid] ** 2 / b[valid], 1, n) / n
    identity = var[valid] / (mean[valid] ** 2 + var[valid])
    err = float(np.max(np.abs(identity - ess[valid]), initial=0))
    if err > EPS:
        raise ValueError("ESS identity failed")
    ess[ess < EPS] = 0
    return ess, var / np.maximum(mean, B) ** 2, ~valid, err


def sparse(f, p):
    """Suppress scores below the selected percentile and rescale the upper tail."""
    tau = float(np.quantile(f, 1 - p, method="linear"))
    s = np.clip((f - tau) / max(1 - tau, EPS), 0, 1) if tau < 1 else np.zeros_like(f)
    return s, tau


def rank_match(weight, score, reverse=False, seed=12026):
    """Transfer a donor distribution by rank so placement can vary at fixed histogram."""
    flat = score.ravel()
    perm = np.random.default_rng(seed).permutation(flat.size)
    order = perm[np.argsort(flat[perm], kind="stable")]
    out = np.empty_like(order, dtype=weight.dtype)
    out[order] = np.sort(weight, axis=None)[:: -1 if reverse else 1]
    return out.reshape(score.shape)


def verify(weight, rho, histogram=None, center=True):
    """Check positivity, mean penalty and optional donor histogram preservation."""
    if (
        weight.dtype != np.float32
        or not np.isfinite(weight).all()
        or weight.min() < rho * 0.1 - 1e-6
        or weight.max() > rho * 1.9 + 1e-6
    ):
        raise ValueError("Penalty outside prescribed bounds")
    if center and abs(weight.mean(dtype=np.float64) - rho) > 1e-6:
        raise ValueError("Incorrect center")
    # Compare the sorted values exactly. Matching only the mean could hide a change in penalty
    # spread as well as placement.
    if histogram is not None and not np.array_equal(
        np.sort(weight, axis=None), np.sort(histogram, axis=None)
    ):
        raise ValueError("Changed histogram")


def low_spp(bundle, fixed, ps):
    """Keep the E02 float32 luminance projection for exact historical parity."""
    samples = bundle["samples"]
    guides = [bundle[k] for k in ("normal", "depth", "albedo")]
    scores, historical = timed(lambda: make_scores(bundle, fixed))
    old = samples @ LUMA
    v = old.var(0, dtype=np.float64, ddof=1) / len(old)
    f = dominance(old)
    if not np.array_equal(scale(f), scores["firefly"]):
        raise ValueError("Dominance drift")
    raw = {
        "firefly": f,
        "variance": v,
        "variance-firefly": scores["variance-firefly"],
        "pooled-relative": np.sqrt(_pool(v, *guides))
        / np.maximum(old.mean(0, dtype=np.float64), B),
    }
    start = perf_counter()
    lum = samples @ LUMA.astype(np.float64)
    mean = lum.mean(0)
    common = perf_counter() - start
    start = perf_counter()
    dark, count, med = deficit(mean, *guides)
    raw["dark-deficit"] = dark
    scores["dark-deficit"] = scale(dark)
    times = {"dark-deficit": common + perf_counter() - start}
    start = perf_counter()
    negative = int((lum < 0).sum())
    ess, rel, uninformative, err = concentration(lum)
    for key, value in (("ess", ess), ("relative-variance", rel)):
        raw[key], scores[key] = value, scale(value)
    times["ess"] = times["relative-variance"] = common + perf_counter() - start
    extra = {
        "support": count,
        "insufficient": count < 4,
        "median": med,
        "uninformative": uninformative,
        "mean": mean,
        "zero": (lum <= 1e-8).all(0),
    }
    checks = {
        "negative_samples": negative,
        "min_luma": float(lum.min()),
        "ess_identity": err,
        "insufficient_fraction": float((count < 4).mean()),
        "uninformative_fraction": float(uninformative.mean()),
        "tau": {},
    }
    for p in ps:
        start = perf_counter()
        scores[f"sparse-{p}"], checks["tau"][p] = sparse(f, p / 100)
        raw[f"sparse-{p}"] = f
        times[f"sparse-{p}"] = perf_counter() - start
    times["historical"] = historical
    return scores, raw, extra, checks, times


class RGBFilter(OIDNFilter):
    """A separate RT instance, with no auxiliary image bindings."""

    def __init__(self, oidn, shape):
        """Bind only color and output buffers for the guide-free filter."""
        self.oidn = oidn
        self.color = np.empty(shape, np.float32)
        self.output = np.empty_like(self.color)
        self.handle = oidn.NewFilter(oidn.device, b"RT")
        try:
            oidn.check()
            for slot, image in ((b"color", self.color), (b"output", self.output)):
                oidn.SetSharedFilterImage(
                    self.handle, slot, image.ctypes.data, 3, shape[1], shape[0], 0, 0, 0
                )
            oidn.SetFilterBool(self.handle, b"hdr", True)
            oidn.CommitFilter(self.handle)
            oidn.check()
        except Exception:
            if self.handle:
                oidn.ReleaseFilter(self.handle)
            raise


def halves(n, seed=74003):
    """Divide a seeded permutation into two exhaustive disjoint groups."""
    u, v = np.split(np.random.default_rng(seed).permutation(n), 2)
    assert np.array_equal(np.sort(np.r_[u, v]), np.arange(n))
    return u, v


def predict_half(stack, key, model, transform, sigma, oidn):
    """Denoise one sample subset using its own mean image."""
    y = stack.mean(0, dtype=np.float64).astype(np.float32)
    if key == "oidn":
        with RGBFilter(oidn, y.shape) as denoise:
            return y, denoise(y)
    c = sigma / 255
    if key == "1k-spatial":
        c = spatial_sigma(penalty_map(scale(dominance(stack @ LUMA)), 1.0, 0.9), 1.0, c)
    return y, FFDNetDenoiser(model, transform, c)(y)


def split_gains(u, du, v, dv):
    """Score denoising of each half against the independent opposite half."""
    between = rgb2(u, v)
    au, av = between - rgb2(du, v), between - rgb2(dv, u)
    return au, av, np.maximum((au + av) / 2, 0)


def response(samples, y, direct, key, model, transform, sigma, oidn, firefly, seed):
    """Measure disagreement and split-sample gains without access to a reference."""
    start = perf_counter()
    g = np.sqrt(rgb2(y, direct)) / np.maximum(np.sqrt(np.square(y, dtype=np.float64).mean(-1)), B)
    scores = {"disagreement": scale(g)}
    raw = {"disagreement": g}
    times = {"disagreement": perf_counter() - start}
    prod = "firefly-times-disagreement"
    raw[prod] = firefly * scores["disagreement"]
    scores[prod] = scale(raw[prod])
    times[prod] = perf_counter() - start
    start = perf_counter()
    i, j = halves(len(samples), seed)
    args = key, model, transform, sigma, oidn
    (u, du), tu = timed(lambda: predict_half(samples[i], *args))
    (v, dv), tv = timed(lambda: predict_half(samples[j], *args))
    au, av, pos = split_gains(u, du, v, dv)
    raw["split-advantage"], scores["split-advantage"] = pos, scale(pos)
    times["split-advantage"] = perf_counter() - start
    mid = (u.astype(float) + v) / 2
    np.testing.assert_allclose(mid, y, rtol=2e-7, atol=1e-8)
    assert all(np.isfinite(x).all() for x in (du, dv, au, av))
    check = {
        "U": i.tolist(),
        "V": j.tolist(),
        "half_mean_max_abs": float(np.max(np.abs(mid - y))),
        "positive_fraction": float((pos > 0).mean()),
        "sign_agreement": float((np.sign(au) == np.sign(av)).mean()),
        "U_seconds": tu,
        "V_seconds": tv,
        "proxy": "RGB-only proxy" if key == "oidn" else "same model",
    }
    return scores, raw, dict(yU=u, yV=v, dU=du, dV=dv, aU=au, aV=av), check, times


def estimator_weights(scores, raw, rho, cfg):
    """Return fixed solver weights, score provenance and measured construction times."""
    rows = {}

    def add(k, score, fn, hist=None, centered=True):
        """Time construction, verify map constraints and register the source statistic."""
        w, sec = timed(fn)
        verify(w, rho, hist, centered)
        rows[k] = (w, score, sec)
        return w

    add("scalar", None, lambda: np.full_like(scores["firefly"], rho, dtype=np.float32))
    for k in (*cfg["native"][1:], "relative-variance", "split-advantage"):
        add(k, k, lambda: penalty_map(scores[k], rho, 0.9))
    fire = rows["firefly"][0]
    for seed in cfg["shuffle_seeds"]:
        add(f"shuffle-{seed}", "firefly", lambda: shuffle_map(fire, seed), fire)
    for k in cfg["matched"]:
        add(f"rank-{k}", k, lambda: rank_match(fire, raw[k]), fire)
    for p in cfg["sparse_percent"]:
        k = f"sparse-{p}"
        s = scores[k]
        wc = add(f"sparse-centered-{p}", k, lambda: penalty_map(s, rho, 0.9))
        wo = add(
            f"sparse-one-sided-{p}",
            k,
            lambda: np.asarray(rho * (1 + 0.9 * s), np.float32),
            centered=False,
        )
        assert np.all(wo[s == 0] == rho) and np.all(wo >= rho)
        assert np.all(wc[s == 0] == np.float32(rho * (1 - 0.9 * s.mean())))
        add(
            f"sparse-mean-{p}",
            k,
            lambda: np.full_like(wo, wo.mean(dtype=np.float64)),
            centered=False,
        )
        for mode, w in (("centered", wc), ("one-sided", wo)):
            add(
                f"shuffle-sparse-{mode}-{p}",
                k,
                lambda: shuffle_map(w, 12026),
                w,
                mode == "centered",
            )
    return rows
