"""Independent numerical replay of the saved E08 cases from archived pixels."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import digest

from .archive import (
    ART,
    REFS,
    REPORT,
    ROOT6,
    RUN,
    check,
    load,
    read_json,
    read_plan,
    sha256,
    utc,
    write_json,
)
from .run import checked_case, clock_info


def encode(x):
    """Recreate the display transform independently of the scoring implementation."""
    t = np.clip(x.astype(float), 0, None)
    a = t / (1 + t)
    low = a <= 0.0031308
    a[low] *= 12.92
    a[~low] = 1.055 * np.power(a[~low], 1 / 2.4) - 0.055
    return a


def error(x, t):
    """Project the signed RGB residual onto luminance."""
    return np.einsum("ijk,k->ij", x - t, LUMA)


def check_number(stats, key, expected, actual, tol=1e-12):
    """Compare one score within tolerance, treating undefined values separately."""
    if expected is None:
        check(actual is None, key)
        return
    diff = float(abs(expected - actual))
    stats[key] = max(stats[key], diff)
    check(diff <= tol, (key, expected, actual))


def check_prediction(t, y, tau, mask, highlights, raw_rgb, before, d_target, x, row, stats):
    """Recount error transitions and recompute regional and display scores from pixels."""
    e = error(x, t)
    trow, reg, display = row["transitions"], row["regions"], row["display"]
    negative, good, positive = e < -tau, np.abs(e) <= tau, e > tau
    after = [negative, good, positive]
    states = ("neg", "ok", "pos")
    count = 0
    for src, initial in zip(states, before):
        den = int(np.sum(initial))
        check(trow["raw_" + src] == den, src)
        for dst, final in zip(states, after):
            n = int(np.count_nonzero(initial & final))
            count += n
            key = src + "_to_" + dst
            check(n == trow[key], key)
            check_number(stats, "cell rate", n / den if den else None, trow[key + "_rate"])
            check_number(stats, "cell per MP", n * 1e6 / y.size, trow[key + "_per_mp"])
    check(count == trow["pixels"] == 65536, "Transition sum")
    for name, i in (("neg", 0), ("pos", 2)):
        old, new = before[i], after[i]
        exc = (np.abs(e) - tau)[new].sum()
        check_number(stats, "excess", exc, trow["excess_" + name], tol=1e-9)
        check_number(
            stats,
            "new excess",
            (np.abs(e) - tau)[new & ~old].sum(),
            trow["new_excess_" + name],
            1e-9,
        )
        check(int(new.sum()) == trow["output_" + name], name)
        # A new error can arise only outside the original error set. The other three rates use the
        # original set as their denominator.
        for label, mask1, eligible in (
            ("persistent", old & new, old),
            ("corrected", old & good, old),
            ("overcorrected", old & after[2 - i], old),
            ("new", ~old & new, ~old),
        ):
            key = label + "_" + name
            n, den = int(mask1.sum()), int(eligible.sum())
            check(trow[key] == n and trow["eligible_new_" + name] == y.size - old.sum(), key)
            check_number(stats, "event rate", n / den if den else None, trow[key + "_rate"])
            check_number(stats, "event per MP", n * 1e6 / y.size, trow[key + "_per_mp"])
    rgb = math.sqrt(np.sum((x - t) ** 2) / t.size)
    check_number(stats, "rgb_rmse", rgb, reg["rgb_rmse"])
    check_number(stats, "raw_rgb_rmse", raw_rgb, reg["raw_rgb_rmse"])
    check_number(stats, "q", rgb / raw_rgb, reg["q"])
    for key, m in (("dim", mask), ("highlight", highlights)):
        v = e[m]
        check(v.size == reg[key + "_n"] and v.size and not reg[key + "_empty"], key)
        check_number(stats, "RMSE", math.sqrt(np.sum(v**2) / v.size), reg[key + "_rmse"])
        check_number(stats, "bias", v.sum() / v.size, reg[key + "_bias"])
        check_number(stats, "MAE", abs(v).sum() / v.size, reg[key + "_mae"])
        check(
            reg[key + "_negative"] == negative[m].sum()
            and reg[key + "_positive"] == positive[m].sum(),
            key,
        )
    eligible = before[1] & highlights
    n, den = int(negative[eligible].sum()), int(eligible.sum())
    check(n == reg["lost_highlights"] and den == reg["eligible_highlights"], "Lost highlights")
    check_number(stats, "lost rate", n / den if den else None, reg["lost_rate"])
    d = encode(x)
    psnr = peak_signal_noise_ratio(d_target, d, data_range=1)
    ssim = structural_similarity(
        d_target,
        d,
        win_size=11,
        channel_axis=2,
        gaussian_weights=True,
        sigma=1.5,
        data_range=1,
        use_sample_covariance=False,
    )
    check_number(stats, "psnr_db", psnr, display["psnr_db"], 1e-10)
    check_number(stats, "ssim", ssim, display["ssim"], 1e-10)


def main():
    """Replay the archived cases and record discrepancies against the exported scores."""
    run = read_plan()
    h = sha256(RUN)
    receipts = read_json(REPORT / "receipts.json")["records"]
    started = utc()
    largest = Counter()
    n = nmaps = arrays = 0
    for i, e in enumerate(run["cases"], 1):
        result, receipt = checked_case(e, h)
        check(receipt == receipts[e["case"]], "Replay receipt")
        data, targets = load(e, run["scenes"])
        raw = data["beauty"].astype(float)
        maps = Maps(data)
        images = {}
        for model in {m["model"] for m in run["methods"]}:
            path = ROOT6 / model / "locked" / e["case"]
            rec = read_json(path / "record.json")
            rows = {r["method"]: r for r in rec["results"]}
            with np.load(path / "arrays.npz", allow_pickle=False) as z:
                for m in run["methods"]:
                    if m["model"] != model:
                        continue
                    row = rows[m["method"]]
                    a = z[row["array"]]
                    check(digest(a) == row["prediction_sha256"], m["arm"])
                    images[m["arm"]] = a.astype(float)
                    arrays += 1
        check(len(images) == 33 and np.array_equal(images["raw"], raw), e["case"])
        for ref in REFS:
            t = targets[ref]
            y = np.sum(t * LUMA, axis=-1)
            tau = np.maximum(0.02, 0.5 * y)
            raw_error = error(raw, t)
            before = [raw_error < -tau, abs(raw_error) <= tau, raw_error > tau]
            mask, hi = y <= np.percentile(y, 25), y >= np.percentile(y, 99)
            raw_rgb = math.sqrt(np.sum((raw - t) ** 2) / t.size)
            display = encode(t)
            for r in result["rows"]:
                if r["reference"] == ref:
                    check_prediction(
                        t, y, tau, mask, hi, raw_rgb, before, display, images[r["arm"]], r, largest
                    )
                    n += 1
            pix = np.sqrt(((raw - t) ** 2).sum(-1) / 3)
            for row in result["correlations"]:
                if row["reference"] == ref:
                    score = maps.fire if row["map"] == "firefly" else maps.pooled
                    check(digest(score) == row["score_sha256"], row["map"])
                    rho = spearmanr(score.ravel(), pix.ravel()).statistic
                    check_number(largest, "spearman", rho, row["spearman"])
                    nmaps += 1
        if i % 10 == 0:
            elapsed = (utc() - started).total_seconds()
            progress = dict(
                cases=i, scores=n, projected_s=elapsed / i * (120 - i), **clock_info(run)
            )
            print(progress, flush=True)
            write_json(ART / "replay-progress.json", progress)
    check(n == 11880 and nmaps == 720 and arrays == 3960, "Replay coverage")
    out = dict(
        plan=h,
        start=started.isoformat(),
        end=utc().isoformat(),
        scores=n,
        correlations=nmaps,
        arrays=arrays,
        maximum_absolute_discrepancy=dict(largest),
        source=sha256(Path(__file__)),
    )
    write_json(REPORT / "replay.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
