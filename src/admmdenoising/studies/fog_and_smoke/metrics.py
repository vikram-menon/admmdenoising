"""E14 array diagnostics. All classifications and masks are shared within a target."""

from math import fsum, sqrt

import numpy as np

from admmdenoising.core.weights import LUMA, penalty_map
from admmdenoising.studies.bright_dark_errors.metrics import (
    STATES,
    DisplayReference,
    Reference,
    classify,
)
from admmdenoising.studies.input_preprocessing.methods import luminance_statistics

ARMS = ("O", "S", "F")
PAIRS = ("F-O", "F-S", "S-O")
SIGNS = ((2, "pos"), (0, "neg"))
PARTITIONS = {
    "luminance": ("dim", "middle", "highlight"),
    "missed_light": ("other", "black_lit"),
    "frame": ("interior", "outer8"),
    "gradient": ("remainder", "strong"),
    "firefly": ("low", "middle", "high"),
    "rse": ("low", "middle", "high"),
}


def ratio(value, n):
    """Leave the rate undefined when no pixels qualify."""
    return value / n if n else None


def shares(deltas, selected):
    """Compare a group's net error change with its share of absolute scene changes."""
    signed = sum(deltas.values())
    # Opposite changes can cancel in the net total. The absolute share measures how much movement
    # came from these scenes regardless of sign.
    absolute = sum(abs(x) for x in deltas.values())
    part = sum(deltas[k] for k in selected)
    magnitude = sum(abs(deltas[k]) for k in selected)
    return dict(
        net=part,
        sum_abs_parent=magnitude,
        signed_share=ratio(part, signed),
        abs_share=ratio(magnitude, absolute),
    )


def diagnostics(samples, cfg):
    """Recover the frozen dominance map and relative standard error from the same rays."""
    lum, mean, score = luminance_statistics(samples, cfg["floor"])
    w = penalty_map(score, 0.75, 0.9)
    assert abs(w.mean(dtype=float) - 0.75) < 1e-6 and w.min() > 0
    se = np.sqrt(lum.var(axis=0, ddof=1, dtype=float) / len(lum))
    rse = se / np.maximum(mean, cfg["floor"])
    assert np.isfinite(rse).all()
    return score, rse, w


def partitions(ref, score, rse, cfg):
    """Split pixels into diagnostic regions using thresholds shared by all methods."""
    y = ref.y
    p = np.pad(y, 1, mode="edge")
    g = np.hypot(p[2:, 1:-1] - p[:-2, 1:-1], p[1:-1, 2:] - p[1:-1, :-2]) / 2
    cut = float(np.quantile(g, cfg["gradient_quantile"]))
    frame = np.ones(y.shape, bool)
    b = cfg["frame"]
    frame[b:-b, b:-b] = False
    masks = {
        "luminance": np.where(ref.dim, 0, np.where(ref.hi, 2, 1)),
        "missed_light": (ref.raw == 0).all(axis=2) & (y > cfg["missed_threshold"]),
        "frame": frame,
        "gradient": (g >= cut) & (g > 0),
        "firefly": np.digitize(score, cfg["score_edges"]),
        "rse": np.digitize(rse, cfg["rse_edges"]),
    }
    for k, a in masks.items():
        assert a.shape == y.shape and a.min() >= 0 and a.max() < len(PARTITIONS[k])
    return masks, cut


def matrix(start, end):
    """Count transitions between negative, acceptable and positive errors."""
    m = np.bincount((3 * start + end).ravel(), minlength=9).reshape(3, 3)
    assert m.sum() == start.size == end.size
    assert np.array_equal(m.sum(1), np.bincount(start.ravel(), minlength=3))
    assert np.array_equal(m.sum(0), np.bincount(end.ravel(), minlength=3))
    return m


def pair_transition(raw, before, after, base_excess, cand_excess):
    """Track both directions through the raw state as well as the 3 x 3 marginals."""
    m = matrix(before, after)
    row = dict(pixels=raw.size)
    for i, old in enumerate(STATES):
        row["source_" + old] = int(m[i].sum())
        row["target_" + old] = int(m[:, i].sum())
        for j, new in enumerate(STATES):
            row[old + "_to_" + new] = int(m[i, j])
    for i, sign in SIGNS:
        src, dst, stay = int(m[i].sum()), int(m[:, i].sum()), int(m[i, i])
        reenter = (raw == i) & (after == i)
        removed = (raw == i) & (before == i)
        values = dict(
            enter=dst - stay,
            exit=src - stay,
            stay=stay,
            net=dst - src,
            switch_in=int(m[2 - i, i]),
            switch_out=int(m[i, 2 - i]),
            from_ok=int(m[1, i]),
            to_ok=int(m[i, 1]),
            reintroduced_corrected=int((reenter & (before == 1)).sum()),
            reintroduced_reversed=int((reenter & (before == 2 - i)).sum()),
            removed_corrected=int((removed & (after == 1)).sum()),
            removed_reversed=int((removed & (after == 2 - i)).sum()),
            enter_eligible=raw.size - src,
            exit_eligible=src,
            enter_rate=ratio(dst - stay, raw.size - src),
            exit_rate=ratio(src - stay, src),
            enter_per_mp=(dst - stay) * 1e6 / raw.size,
            exit_per_mp=(src - stay) * 1e6 / raw.size,
        )
        assert values["enter"] - values["exit"] == values["net"]
        assert values["enter"] == values["switch_in"] + values["from_ok"]
        assert values["exit"] == values["switch_out"] + values["to_ok"]
        x, z = base_excess[sign], cand_excess[sign]
        common = (before == i) & (after == i)
        values.update(
            enter_excess=float(z[before != i].sum()),
            exit_excess=float(x[after != i].sum()),
            stay_excess_delta=float((z[common] - x[common]).sum()),
        )
        assert (
            abs(
                values["enter_excess"]
                - values["exit_excess"]
                + values["stay_excess_delta"]
                - (z.sum() - x.sum())
            )
            < 1e-9
        )
        row.update({k + "_" + sign: v for k, v in values.items()})
    return row


def region_totals(raw, states, errors, excess, score, masks):
    """Return additive terms, verifying the reconstruction of each whole-frame measure."""
    fields = {"capped": score == 1}
    for i, sign in SIGNS:
        fields["raw_" + sign] = raw == i
    for a in ARMS:
        fields[a + "_sum"] = errors[a]
        fields[a + "_sumsq"] = errors[a] ** 2
        for i, sign in SIGNS:
            out = states[a] == i
            x = excess[a][sign]
            for name, v in (
                ("persistent", out & (raw == i)),
                ("new", out & (raw != i)),
                ("excess", x),
                ("new_excess", x * (raw != i)),
            ):
                fields[a + "_" + name + "_" + sign] = v
    for pair in PAIRS:
        a, b = pair[0], pair[-1]
        for i, sign in SIGNS:
            fields[pair + "_enter_" + sign] = (states[a] == i) & (states[b] != i)
            fields[pair + "_exit_" + sign] = (states[a] != i) & (states[b] == i)
    whole = {k: v.sum() for k, v in fields.items()}
    records = []
    for part, mask in masks.items():
        ids = mask.ravel().astype(np.intp)
        names = PARTITIONS[part]
        n = np.bincount(ids, minlength=len(names))
        assert len(n) == len(names) and n.sum() == raw.size
        bins = [dict(partition=part, region=name, pixels=int(num)) for name, num in zip(names, n)]
        for k, v in fields.items():
            counts = np.bincount(ids, weights=v.ravel(), minlength=len(names))
            is_count = v.dtype == bool
            if is_count:
                assert counts.sum() == whole[k]
            else:
                assert abs(fsum(counts) - whole[k]) <= 1e-9, (part, k, counts, whole[k])
            for row, value in zip(bins, counts):
                row[k] = int(value) if is_count else float(value)
        records.extend(bins)
    return records


def region_rates(row):
    """Normalize regional counts by the relevant pixel totals."""
    n = row["pixels"]
    out = {k: v for k, v in row.items() if not k.endswith(("_sum", "_sumsq"))}
    out["capped_fraction"] = ratio(row["capped"], n)
    for a in ARMS:
        out[a + "_bias"] = ratio(row[a + "_sum"], n)
        out[a + "_luminance_rmse"] = sqrt(row[a + "_sumsq"] / n) if n else None
        for _, s in SIGNS:
            old = row["raw_" + s]
            out["eligible_new_" + s] = n - old
            for metric, den in (("new", n - old), ("persistent", old)):
                k = a + "_" + metric + "_" + s
                out[k + "_rate"] = ratio(row[k], den)
            out[a + "_output_" + s] = row[a + "_new_" + s] + row[a + "_persistent_" + s]
            k = a + "_excess_" + s
            out[k + "_per_mp"] = ratio(row[k] * 1e6, n)
            out[a + "_persistent_excess_" + s] = row[k] - row[a + "_new_excess_" + s]
    for pair in PAIRS:
        for _, s in SIGNS:
            src = out[pair[-1] + "_output_" + s]
            net = out[pair[0] + "_output_" + s] - src
            assert net == row[pair + "_enter_" + s] - row[pair + "_exit_" + s]
            out[pair + "_net_" + s] = net
            for k, den in (("enter", n - src), ("exit", src)):
                key = pair + "_" + k + "_" + s
                out[key + "_rate"] = ratio(out[key], den)
    if not n:
        return {k: v if k in ("partition", "region", "pixels") else None for k, v in out.items()}
    return out


def score_frame(y, images, targets, score, rse, cfg):
    """Score the three frozen arms before partitioning their paired errors."""
    scores, pairs, regions = [], [], []
    for ref_id, target in targets.items():
        ref = Reference(y, target)
        display = DisplayReference(target)
        states, errors, excess = {}, {}, {}
        # Complete official frame scores before making any diagnostic partition.
        for a in ARMS:
            image = images[a]
            tr, metrics = ref.score(image)
            err = errors[a] = (image - target) @ LUMA
            states[a] = classify(err, ref.tau)
            m = matrix(ref.before, states[a])
            for i, src in enumerate(STATES):
                for j, dst in enumerate(STATES):
                    assert tr[src + "_to_" + dst] == m[i, j]
            excess[a] = {s: np.maximum((i - 1) * err - ref.tau, 0) for i, s in SIGNS}
            scores.append(
                dict(
                    reference=ref_id,
                    arm=a,
                    **tr,
                    **metrics,
                    **display.score(image),
                    excess_total=tr["excess_pos"] + tr["excess_neg"],
                    capped=int((score == 1).sum()),
                    capped_fraction=float((score == 1).mean()),
                )
            )
        for pair in PAIRS:
            a, b = pair[0], pair[-1]
            row = pair_transition(ref.before, states[b], states[a], excess[b], excess[a])
            pairs.append(dict(reference=ref_id, contrast=pair, **row))
        masks, cut = partitions(ref, score, rse, cfg)
        bins = region_totals(ref.before, states, errors, excess, score, masks)
        regions.extend(dict(reference=ref_id, gradient_p90=cut, **v) for v in bins)
    return dict(scores=scores, pairs=pairs, regions=regions)


def extrema(change, size=64):
    """Sum all windows. Resolve floating-point near-ties with direct accurate sums."""
    # A zero border lets four cumulative sums describe every
    # crop, including those touching an edge.
    p = np.pad(change, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = p[size:, size:] - p[:-size, size:] - p[size:, :-size] + p[:-size, :-size]
    bound = 16 * np.finfo(float).eps * sum(change.shape) * np.abs(change).sum()
    result = {}
    for name, mult in (("increase", 1), ("decrease", -1)):
        objective = mult * sums
        candidates = np.argwhere(objective >= objective.max() - bound)
        # A constant array has only ties.
        if np.ptp(change) == 0:
            candidates = candidates[:1]

        def value(index):
            """Break near-ties using an accurately summed crop error."""
            y, x = index
            return mult * fsum(change[y : y + size, x : x + size].ravel())

        y, x = max(candidates, key=value)
        v = mult * value((y, x))
        result[name] = dict(x=int(x), y=int(y), delta=v, present=bool(mult * v > 0))
    return result
