"""Array-only artifact and display scores for E08 and subsequent locked evaluation.

Build one Reference per raw observation and target. Pass linear RGB arrays.
There are no readers, method selection, file writes or inference calls here.
"""

import numpy as np
from scipy.stats import rankdata

from admmdenoising.core.weights import LUMA

POLICY = dict(
    absolute=0.02, relative=0.5, dim=0.25, highlight=0.99, window=11, sigma=1.5, peak=1, exposure=1
)
STATES = ("neg", "ok", "pos")


def _rgb(a, shape=None):
    """Validate aligned, finite RGB data and promote to double precision."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 3 or a.shape[-1] != 3 or not a.size or (shape and a.shape != shape):
        raise ValueError("Expected aligned H x W x 3 linear RGB")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite RGB")
    return a


def _ratio(x, n):
    """Leave rates undefined for empty regions."""
    return x / n if n else None


def _rms(x):
    """Compute the root mean square over nonempty regions only."""
    return float(np.sqrt(np.mean(x * x))) if x.size else None


def display_rgb(rgb):
    """Unit exposure, Reinhard per component, then sRGB. No quantization."""
    x = np.maximum(_rgb(rgb), 0)
    v = x / (1 + x)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def _blur(x):
    # Discard the border for which a full 11x11 window isn't available.
    """Apply the Gaussian window and retain the valid interior for SSIM."""
    import cv2

    n = POLICY["window"]
    b = n // 2
    return cv2.GaussianBlur(x, (n, n), POLICY["sigma"])[b:-b, b:-b]


class DisplayReference:
    """Cache the target moments, using population covariance and valid windows."""

    def __init__(self, target):
        """Cache display-space means and variances once for all predictions of this target."""
        self.t = display_rgb(target)
        if min(self.t.shape[:2]) < POLICY["window"]:
            raise ValueError("Image smaller than SSIM window")
        self.mu = _blur(self.t)
        self.var = _blur(self.t * self.t) - self.mu**2

    def score(self, image):
        """Compute display MSE, PSNR and windowed SSIM against the cached target."""
        p = display_rgb(_rgb(image, self.t.shape))
        mse = float(np.mean((p - self.t) ** 2))
        mp = _blur(p)
        vp = _blur(p * p) - mp**2
        cov = _blur(p * self.t) - mp * self.mu
        c1, c2 = 0.01**2, 0.03**2
        ssim = (
            (2 * mp * self.mu + c1)
            * (2 * cov + c2)
            / ((mp**2 + self.mu**2 + c1) * (vp + self.var + c2))
        )
        return dict(
            psnr_db=-10 * float(np.log10(mse)) if mse else float("inf"),
            ssim=float(ssim.mean(axis=(0, 1)).mean()),
            display_mse=mse,
        )


def classify(error, tau):
    """Codes 0, 1, 2 for negative, within tolerance and positive respectively."""
    return np.where(error < -tau, 0, np.where(error > tau, 2, 1)).astype(np.int8)


def transitions(before, after, error, tau):
    """Count signed luminance error transitions and their excess above tolerance.

    Rows represent the original state and columns the predicted state. The three states are
    too dark, within tolerance and too bright. Rates condition on eligible starting pixels,
    while per-megapixel counts use the entire frame. A rate is undefined if its eligible set
    is empty.
    """
    n = before.size
    # Encode each pair as one base-three index. Empty transitions still need a cell in the table.
    mat = np.bincount((3 * before + after).ravel(), minlength=9).reshape(3, 3)
    if mat.sum() != n:
        raise ValueError("Incomplete transitions")
    out = dict(pixels=n)
    for i, start in enumerate(STATES):
        den = int(mat[i].sum())
        out["raw_" + start] = den
        for j, end in enumerate(STATES):
            name = start + "_to_" + end
            k = int(mat[i, j])
            out[name] = k
            out[name + "_per_mp"] = k * 1e6 / n
            out[name + "_rate"] = _ratio(k, den)
    for i, sign in ((0, "neg"), (2, "pos")):
        old = int(mat[i].sum())
        total = int(mat[:, i].sum())
        new = total - int(mat[i, i])
        out["output_" + sign] = total
        out["eligible_new_" + sign] = n - old
        for name, count, den in (
            ("persistent", int(mat[i, i]), old),
            ("corrected", int(mat[i, 1]), old),
            ("overcorrected", int(mat[i, 2 - i]), old),
            ("new", new, n - old),
        ):
            key = name + "_" + sign
            out[key] = count
            out[key + "_per_mp"] = count * 1e6 / n
            out[key + "_rate"] = _ratio(count, den)
        excess = np.maximum((error if i == 2 else -error) - tau, 0)
        amount = float(excess.sum())
        out["excess_" + sign] = amount
        out["excess_" + sign + "_per_mp"] = amount * 1e6 / n
        out["excess_" + sign + "_per_outlier"] = _ratio(amount, total)
        out["new_excess_" + sign] = float(excess[before != i].sum())
    return out


class Reference:
    """A scoring context for one reference. Rebuild for the mean, A and B."""

    def __init__(self, raw, target):
        """Fix luminance thresholds, raw error states and eligible highlights for this target."""
        self.t = _rgb(target)
        self.raw = _rgb(raw, self.t.shape)
        self.y = self.t @ LUMA
        self.tau = np.maximum(POLICY["absolute"], POLICY["relative"] * self.y)
        self.p25, self.p99 = np.quantile(self.y, [POLICY["dim"], POLICY["highlight"]])
        self.dim = self.y <= self.p25
        self.hi = self.y >= self.p99
        d = self.raw - self.t
        self.raw_rmse = _rms(d)
        self.before = classify(d @ LUMA, self.tau)
        # Count newly damaged highlights only where the raw value was within tolerance.
        self.eligible = self.hi & (self.before == 1)

    def score(self, image):
        """Return transition and regional dictionaries. Empty denominators are None."""
        p = _rgb(image, self.t.shape)
        d = p - self.t
        e = d @ LUMA
        after = classify(e, self.tau)
        rgb = _rms(d)
        eligible = int(self.eligible.sum())
        lost = int((self.eligible & (after == 0)).sum())
        out = dict(
            rgb_rmse=rgb,
            raw_rgb_rmse=self.raw_rmse,
            q=_ratio(rgb, self.raw_rmse),
            zero_denominator=self.raw_rmse == 0,
            p25=float(self.p25),
            p99=float(self.p99),
            luminance_rmse=_rms(e),
            luminance_bias=float(e.mean()),
            eligible_highlights=eligible,
            lost_highlights=lost,
            lost_rate=_ratio(lost, eligible),
            lost_per_mp=lost * 1e6 / e.size,
        )
        for label, mask in (("dim", self.dim), ("highlight", self.hi)):
            v = e[mask]
            out[label + "_n"] = int(v.size)
            out[label + "_empty"] = not v.size
            out[label + "_rmse"] = _rms(v)
            out[label + "_mae"] = float(np.abs(v).mean()) if v.size else None
            out[label + "_bias"] = float(v.mean()) if v.size else None
            out[label + "_negative"] = int((after[mask] == 0).sum())
            out[label + "_positive"] = int((after[mask] == 2).sum())
        return transitions(self.before, after, e, self.tau), out

    def correlation(self, score):
        """Spearman on a single image, with ties at their mean rank."""
        if score.shape != self.y.shape or not np.isfinite(score).all():
            raise ValueError("Expected finite registered scores")
        error = np.sqrt(np.mean((self.raw - self.t) ** 2, axis=-1))
        a, b = [rankdata(x, method="average") for x in (score, error)]
        ca, cb = bool(np.ptp(a) == 0), bool(np.ptp(b) == 0)
        rho = None if ca or cb else float(np.corrcoef(a, b)[0, 1])
        return dict(spearman=rho, constant_map=ca, constant_error=cb, pixels=a.size)


def crop_box(scalar, weighted, target, size=64):
    """Return (x, y, x0, y0, signed change) at the first absolute maximum."""
    t = _rgb(target)
    h, w = t.shape[:2]
    if not 0 < size <= min(h, w):
        raise ValueError("Invalid crop size")
    change = ((_rgb(weighted, t.shape) - t) @ LUMA) ** 2 - ((_rgb(scalar, t.shape) - t) @ LUMA) ** 2
    y, x = map(int, np.unravel_index(np.argmax(np.abs(change)), (h, w)))
    x0 = min(max(0, x - size // 2), w - size)
    y0 = min(max(0, y - size // 2), h - size)
    return x, y, x0, y0, float(change[y, x])
