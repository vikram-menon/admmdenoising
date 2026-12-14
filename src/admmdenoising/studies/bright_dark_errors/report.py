"""E08 paired, parent-balanced estimates and reference-sensitivity tables."""

import csv
import gzip
import io
from collections import Counter
from contextlib import ExitStack, contextmanager
from itertools import product

import numpy as np

from .archive import (
    CFG,
    ID,
    REFS,
    REPORT,
    RUN,
    SPLIT,
    check,
    ledger,
    read_json,
    read_plan,
    sha256,
    write_json,
)
from .run import checked_case, clock_info

PAIRED = (
    "q",
    "rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "dim_mae",
    "highlight_rmse",
    "highlight_bias",
    "highlight_mae",
    "lost_highlights",
    "psnr_db",
    "ssim",
    "persistent_pos",
    "corrected_pos",
    "new_pos",
    "overcorrected_pos",
    "output_pos",
    "excess_pos",
    "persistent_neg",
    "corrected_neg",
    "new_neg",
    "overcorrected_neg",
    "output_neg",
    "excess_neg",
    "dim_negative",
    "dim_positive",
)
OTHER = (
    "raw_rgb_rmse",
    "luminance_bias",
    "luminance_rmse",
    "dim_n",
    "highlight_n",
    "eligible_highlights",
    "raw_pos",
    "raw_ok",
    "raw_neg",
    "highlight_negative",
    "highlight_positive",
    "new_excess_pos",
    "new_excess_neg",
)
CELLS = tuple(f"{a}_to_{b}" for a, b in product(("neg", "ok", "pos"), repeat=2))
METRICS = PAIRED + OTHER + CELLS
HIGHER = ("ssim", "psnr_db", "corrected_pos", "corrected_neg", "spearman")
SIGNED = ("dim_bias", "highlight_bias")
MAPS = ("firefly", "pooled")
EPS = CFG["tie"]


@contextmanager
def table(name):
    """Write plain or reproducibly compressed CSV, replacing only completed files."""
    path = REPORT / name
    tmp = path.with_suffix(path.suffix + ".pending")
    with ExitStack() as stack:
        raw = stack.enter_context(tmp.open("wb"))
        if name.endswith(".gz"):
            raw = stack.enter_context(
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5)
            )
        stream = stack.enter_context(io.TextIOWrapper(raw, encoding="utf8", newline=""))
        writer = None

        def append(row):
            """Take the column order from the first row and stream subsequent records."""
            nonlocal writer
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            check(len(row) == len(writer.fieldnames), name)
            writer.writerow(row)

        yield append
        check(writer is not None, name)
    tmp.replace(path)


def comparisons(models):
    """Yield matched candidate and baseline arms, including direct denoiser controls."""
    for m in models:
        direct, scalar, fire, pool = [
            m + "/" + s for s in ("single", "scalar", "firefly", "pooled")
        ]
        yield from [
            (direct, "raw"),
            (scalar, direct),
            (fire, scalar),
            (pool, scalar),
            (pool, fire),
            (fire, direct),
            (pool, direct),
        ]
    yield "optix/single", "oidn/single"
    yield "1k-spatial/pooled", "oidn/single"


def key(e):
    """Copy observation identifiers into the score and provenance tables."""
    return dict(
        run=ID,
        split=SPLIT,
        case=e["case"],
        parent=e["parent"],
        family=e["family"],
        spp=e["spp"],
        repeat=e["repeat"],
    )


def collect(run, index):
    """Align method scores and map diagnostics by case while checking saved receipts."""
    arms = [m["arm"] for m in run["methods"]]
    cases = run["cases"]
    tensor = np.full((len(cases), 3, len(arms), len(METRICS)), np.nan)
    maps = np.full((len(cases), 3, 2), np.nan)
    plan_hash = sha256(RUN)
    receipts = read_json(REPORT / "receipts.json")
    check(receipts["plan"] == plan_hash, "Plan change")
    counts = Counter()
    maximum = Counter()
    with ExitStack() as stack:
        names = ("regions", "transitions", "display", "correlations", "archives", "per-case")
        writers = {
            n: stack.enter_context(table(n + ".csv" + (".gz" if n == "per-case" else "")))
            for n in names
        }
        for i, e in enumerate(cases):
            result, receipt = checked_case(e, plan_hash)
            check(receipt == receipts["records"][e["case"]], e["case"])
            for k, v in result["max_error"].items():
                maximum[k] = max(maximum[k], v)
            for name, record in result["archives"].items():
                writers["archives"](dict(**key(e), archive_id=name, **record))
                counts["bytes_verified"] += record["bytes"]
                counts["archives"] += 1
                counts["E05_exact" if name == "E05" else "E06_verified"] += record["selected"]
            for r in result["rows"]:
                arm, ref = r["arm"], r["reference"]
                j, k = REFS.index(ref), arms.index(arm)
                check(np.isnan(tensor[i, j, k]).all(), "Duplicate cell")
                base = dict(**key(e), reference=ref, arm=arm)
                for name in ("transitions", "regions", "display"):
                    writers[name]({**base, **r[name]})
                v = {**r["regions"], **r["transitions"], **r["display"]}
                tensor[i, j, k] = [v[x] for x in METRICS]
                source = index[e["case"], arm, ref]
                details = result["provenance"][arm]
                meta = {
                    k: source[k]
                    for k in (
                        "dataset",
                        "layout",
                        "resolution",
                        "method",
                        "model",
                        "training_seed",
                        "checkpoint",
                        "conditioning",
                        "solver",
                        "alpha",
                        "rho",
                        "sigma_255",
                        "step",
                        "prediction",
                        "array",
                        "prediction_sha256",
                        "input_digest",
                        "input_sha256",
                        "ref_a_sha256",
                        "ref_b_sha256",
                        "status",
                        "w_sha256",
                        "c_sha256",
                        "source_run",
                        "source_stage",
                    )
                }
                costs = {"archived_" + k: v for k, v in source.items() if k.endswith("_s")}
                writers["per-case"](
                    {**base, **meta, **details, **costs, **{k: v[k] for k in METRICS}}
                )
                for k in ("zero_denominator", "dim_empty", "highlight_empty"):
                    counts[k] += int(v[k])
                counts["no_eligible_highlights"] += int(not v["eligible_highlights"])
                counts["scores"] += 1
            for r in result["correlations"]:
                j, k = REFS.index(r["reference"]), MAPS.index(r["map"])
                check(np.isnan(maps[i, j, k]), "Duplicate map")
                maps[i, j, k] = r["spearman"]
                writers["correlations"]({**key(e), **r})
                counts["correlations"] += 1
                counts["constant_map"] += int(r["constant_map"])
                counts["constant_error"] += int(r["constant_error"])
    check(
        np.isfinite(tensor).all() and np.isfinite(maps).all(),
        "Incomplete data or undefined metric. Preserve flags and limit comparisons to common support.",
    )
    return arms, tensor, maps, dict(counts), dict(maximum)


def groups(cases):
    """Slice the same cases by scene, family and sample budget for paired summaries."""
    parents = sorted({e["parent"] for e in cases})
    ix = {(e["parent"], e["spp"], e["repeat"]): i for i, e in enumerate(cases)}
    idx = np.array([[[ix[p, s, r] for r in (1, 2, 3)] for s in (8, 32)] for p in parents])
    check(len(np.unique(idx)) == len(ix) == 120, "Missing or repeated case")
    fam = np.array([cases[k]["family"] for k in idx[:, 0, 0]])
    for spp, cols in ((0, slice(None)), (8, slice(0, 1)), (32, slice(1, 2))):
        yield "all", "all", spp, idx[:, cols], parents
        for name in sorted(set(fam)):
            yield (
                "family",
                name,
                spp,
                idx[fam == name, cols],
                [p for p, f in zip(parents, fam) if f == name],
            )
        for i, p in enumerate(parents):
            yield "parent", p, spp, idx[i : i + 1, cols], [p]


def boot(n):
    """Encode each bootstrap sample as normalized counts of its scene IDs."""
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    idx = rng.integers(n, size=(CFG["bootstrap"]["draws"], n))
    # Multiplying by these weights reuses the same sampled scenes for every method and metric.
    return np.stack([(idx == j).sum(1) for j in range(n)], axis=1) / n


def intervals(weights, a, b):
    """Draw identical scene IDs for both sides and calculate ratios inside each draw."""
    n = a.shape[0]
    left, right = a.reshape(n, -1), b.reshape(n, -1)
    result = np.full((4, left.shape[1]), np.nan)
    for j in range(0, left.shape[1], 32):
        s = slice(j, j + 32)
        x, y = weights @ left[:, s], weights @ right[:, s]
        result[:2, s] = np.quantile(x - y, [0.025, 0.975], axis=0)
        valid = np.all(y != 0, axis=0)
        if valid.any():
            result[2:, s][:, valid] = np.quantile(
                100 * (1 - x[:, valid] / y[:, valid]), [0.025, 0.975], axis=0
            )
    return result.reshape((4,) + a.shape[1:])


def stats(metric, left, right, labels):
    """Report the paired effect, relative gain and direction across labeled scenes."""
    d = left - right
    higher = metric in HIGHER
    signed = metric in SIGNED
    better = d if higher else -d
    w, l = int((better > EPS).sum()), int((better < -EPS).sum())
    a, b = float(left.mean()), float(right.mean())
    return dict(
        candidate_mean=a,
        baseline_mean=b,
        delta=a - b,
        gain_pct=100 * (1 - a / b) if not (signed or higher) and b else None,
        direction="signed" if signed else "higher" if higher else "lower",
        wins=None if signed else w,
        ties=None if signed else len(labels) - w - l,
        losses=None if signed else l,
        min_delta=float(d.min()),
        max_delta=float(d.max()),
        min_parent=labels[d.argmin()],
        max_parent=labels[d.argmax()],
    )


def sign(x):
    """Classify a difference as positive, negative or tied within numerical tolerance."""
    return int(x > EPS) - int(x < -EPS)


def totals(block):
    """Sum transition counts before deriving rates over the pooled pixels."""
    sums = {
        k: int(round(v))
        for k, v in zip(METRICS, block.sum(0))
        if k in CELLS
        or k
        in (
            "raw_pos",
            "raw_ok",
            "raw_neg",
            "output_pos",
            "output_neg",
            "persistent_pos",
            "corrected_pos",
            "new_pos",
            "overcorrected_pos",
            "persistent_neg",
            "corrected_neg",
            "new_neg",
            "overcorrected_neg",
            "eligible_highlights",
            "lost_highlights",
            "dim_negative",
            "dim_positive",
            "dim_n",
            "highlight_n",
        )
    }
    n = len(block) * 65536
    check(sum(sums[k] for k in CELLS) == n, "Pixel total")
    stats = {"total_" + k: v for k, v in sums.items()}
    for s in ("pos", "neg"):
        for field in ("persistent", "new", "corrected", "overcorrected", "output"):
            key = field + "_" + s
            v = sums[key]
            denominator = sums["raw_" + s]
            if field == "new":
                denominator = n - denominator
            if field == "output":
                denominator = n
            stats[key + "_rate"] = v / denominator if denominator else None
            stats[key + "_per_mp"] = v * 1e6 / n
    den = sums["eligible_highlights"]
    stats["lost_rate"] = sums["lost_highlights"] / den if den else None
    return stats


def summarize(run, arms, x, maps):
    """Write balanced method summaries and paired effects for every reporting group."""
    cases = run["cases"]
    pairs = list(comparisons(CFG["models"]))
    left, right = np.array([(arms.index(a), arms.index(b)) for a, b in pairs]).T
    check(len(set(pairs)) == len(pairs), "Repeated contrasts")
    weights = boot(20)
    metrics = slice(0, len(PAIRED))
    with ExitStack() as stack:

        def open_csv(name):
            """Keep each table open until the entire set of comparisons has been written."""
            return stack.enter_context(table(name))

        overall = open_csv("summary.csv")
        grouped = open_csv("by-group.csv.gz")
        pairs_out = open_csv("paired.csv.gz")
        effects = open_csv("effects.csv")
        groups_out = open_csv("group-effects.csv.gz")
        sensitivity = open_csv("reference-sensitivity.csv")
        map_out = open_csv("map-summary.csv")
        for i, e in enumerate(cases):
            for ri, ref in enumerate(REFS):
                d = x[i, ri, left, metrics] - x[i, ri, right, metrics]
                for (a, b), v in zip(pairs, d):
                    pairs_out(
                        dict(
                            **key(e), reference=ref, candidate=a, baseline=b, **dict(zip(PAIRED, v))
                        )
                    )
        for scope, name, spp, idx, labels in groups(cases):
            block = dict(
                scope=scope, group=name, spp=spp, parents=len(labels), observations=idx.size
            )
            # (parents, spp, render repeat, target, method, score)
            parent_x = x[idx].mean(2).mean(1)
            parent_m = maps[idx].mean(2).mean(1)
            means = parent_x.mean(0)
            signs = {}
            for j, ref in enumerate(REFS):
                base = dict(**block, reference=ref)
                ma, mb = parent_m[:, j, 1], parent_m[:, j, 0]
                map_effect = stats("spearman", ma, mb, labels)
                lo, hi = intervals(weights, ma, mb)[:2] if scope == "all" else (None, None)
                map_out(
                    dict(**base, pooled=ma.mean(), firefly=mb.mean(), lo=lo, hi=hi, **map_effect)
                )
                for k, arm in enumerate(arms):
                    raw = x[idx.ravel(), j, k]
                    record = dict(**base, arm=arm, **dict(zip(METRICS, means[j, k])), **totals(raw))
                    (overall if scope == "all" else grouped)(record)
                values = parent_x[:, j, :, :]
                a, b = values[:, left, metrics], values[:, right, metrics]
                deltas = a.mean(0) - b.mean(0)
                if scope == "all":
                    ci = intervals(weights, a, b)
                    obs = x[idx.ravel(), j, :, :]
                    obs_d = obs[:, left, metrics] - obs[:, right, metrics]
                    negative, positive = (obs_d < -EPS).sum(0), (obs_d > EPS).sum(0)
                for p, (aa, bb) in enumerate(pairs):
                    pair = dict(**base, candidate=aa, baseline=bb)
                    if scope != "all":
                        groups_out(dict(**pair, **dict(zip(PAIRED, deltas[p]))))
                        continue
                    for k, metric in enumerate(PAIRED):
                        s = stats(metric, a[:, p, k], b[:, p, k], labels)
                        low, high, gl, gh = ci[:, p, k]
                        ratio = s["gain_pct"] is not None and np.isfinite([gl, gh]).all()
                        effects(
                            dict(
                                **pair,
                                metric=metric,
                                **s,
                                lo_delta=low,
                                hi_delta=high,
                                lo_gain=gl if ratio else None,
                                hi_gain=gh if ratio else None,
                                obs_lower=negative[p, k],
                                obs_equal=idx.size - negative[p, k] - positive[p, k],
                                obs_higher=positive[p, k],
                            )
                        )
                        signs.setdefault((aa, bb, metric), []).append(s["delta"])
            for (aa, bb, metric), d in signs.items():
                directions = {sign(z) for z in d}
                sensitivity(
                    dict(
                        **block,
                        candidate=aa,
                        baseline=bb,
                        metric=metric,
                        mean=d[0],
                        A=d[1],
                        B=d[2],
                        reversal=(-1 in directions and 1 in directions),
                        change=len(directions) > 1,
                        strict_reversal=min(d) < 0 < max(d),
                    )
                )
    return len(pairs)


def main():
    """Collect verified case scores and publish analysis tables with coverage counts."""
    run = read_plan()
    index = ledger(run["cases"], run["methods"])
    arms, x, maps, counts, errors = collect(run, index)
    print("Verified rows", counts, flush=True)
    n = summarize(run, arms, x, maps)
    coverage = dict(
        run=ID,
        plan=sha256(RUN),
        expected=CFG["expected"],
        parents=20,
        cases=len(x),
        methods=len(arms),
        predictions=len(x) * len(arms),
        contrasts=n,
        paired=n * len(x) * 3,
        historical_max_abs_delta=errors,
        **counts,
    )
    check(all(coverage[k] == v for k, v in CFG["expected"].items()), "Coverage mismatch")
    outputs = (
        "archives.csv",
        "correlations.csv",
        "regions.csv",
        "transitions.csv",
        "display.csv",
        "per-case.csv.gz",
        "summary.csv",
        "by-group.csv.gz",
        "paired.csv.gz",
        "effects.csv",
        "group-effects.csv.gz",
        "reference-sensitivity.csv",
        "map-summary.csv",
    )
    coverage["hashes"] = {name: sha256(REPORT / name) for name in outputs}
    write_json(REPORT / "coverage.json", coverage)
    print("Contrasts", n, clock_info(run), flush=True)


if __name__ == "__main__":
    main()
