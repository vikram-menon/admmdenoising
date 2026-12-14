"""Re-read E08's exported CSVs, check pair reductions, intervals and all PNG tiles."""

from collections import Counter
from itertools import product
from math import fsum
from pathlib import Path

import numpy as np
from PIL import Image

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.sample_statistics.engine import digest

from .archive import (
    CFG,
    REFS,
    REPORT,
    ROOT6,
    RUN,
    V6,
    check,
    load,
    read_json,
    read_plan,
    read_rows,
    sha256,
    verify,
    write_json,
)
from .report import CELLS, EPS, HIGHER, MAPS, METRICS, PAIRED, SIGNED, comparisons
from .run import checked_case, clock_info


def close(x, y, tol=1e-11):
    """Require numeric agreement within the export tolerance."""
    check(abs(float(x) - float(y)) <= tol, (x, y))


def same(csv_row, data):
    """Check a CSV row against independently reconstructed fields."""
    for k, v in data.items():
        check(csv_row[k] == ("" if v is None else str(v)), (k, csv_row[k], v))


def unique(records, fields):
    """Index rows by a composite key and reject duplicates."""
    out = {}
    for row in records:
        key = tuple(row[k] for k in fields.split())
        check(key not in out, (fields, key))
        out[key] = row
    return out


def validate_csv(run):
    """Reassemble score and map arrays while checking table coverage."""
    counts = Counter()
    x, maps = {}, {}
    h = sha256(RUN)
    streams = {
        name: iter(read_rows(REPORT / (name + ".csv")))
        for name in ("transitions", "regions", "display", "correlations", "archives")
    }
    streams["scores"] = iter(read_rows(REPORT / "per-case.csv.gz"))
    receipts = read_json(REPORT / "receipts.json")["records"]
    for e in run["cases"]:
        case = e["case"]
        data, receipt = checked_case(e, h)
        check(receipt == receipts[case], "receipt")
        common = {k: e[k] for k in ("case", "family", "parent", "spp", "repeat", "split")}
        for name, rec in data["archives"].items():
            same(next(streams["archives"]), dict(**common, archive_id=name, **rec))
            counts["archives"] += 1
        for rec in data["rows"]:
            base = dict(**common, arm=rec["arm"], reference=rec["reference"])
            for name in ("transitions", "regions", "display"):
                same(next(streams[name]), {**base, **rec[name]})
            row = next(streams["scores"])
            same(row, base)
            same(row, data["provenance"][rec["arm"]])
            key = (case, rec["reference"], rec["arm"])
            check(key not in x and row["status"] == "ok", key)
            vals = {**rec["transitions"], **rec["regions"], **rec["display"]}
            same(row, {k: vals[k] for k in METRICS})
            x[key] = np.array([float(row[k]) for k in METRICS])
            check(sum(vals[k] for k in CELLS) == 65536, "transition sum")
            counts["scores"] += 1
        for rec in data["correlations"]:
            same(next(streams["correlations"]), {**common, **rec})
            key = case, rec["reference"], rec["map"]
            check(key not in maps and not rec["constant_map"] and not rec["constant_error"], key)
            maps[key] = rec["spearman"]
            counts["maps"] += 1
    check(all(next(s, None) is None for s in streams.values()), "Unexpected extra rows")
    check(len(x) == 11880 and len(maps) == 720 and counts["archives"] == 1200, counts)
    return x, maps, counts


def verify_reductions(run, x, maps, counts):
    """Rebuild matched pairs, scene means and bootstrap inputs from the flat tables."""
    methods = {m["arm"]: m["method"] for m in run["methods"]}
    pairs = list(comparisons(CFG["models"]))
    keys = set()
    for r in read_rows(REPORT / "paired.csv.gz"):
        c, ref, a, b = (r[k] for k in ("case", "reference", "candidate", "baseline"))
        check((a, b) in pairs and (c, ref, a, b) not in keys, (c, ref, a, b))
        keys.add((c, ref, a, b))
        d = (x[c, ref, a] - x[c, ref, b])[: len(PAIRED)]
        check(np.array_equal(d, [float(r[m]) for m in PAIRED]), "pair mismatch")
    check(len(keys) == len(pairs) * 120 * 3, "pair total")
    counts["paired"] = len(keys)
    old = unique(
        (
            r
            for r in read_rows(V6 / "summary.csv")
            if r["split"] == "audit-v2" and r["method"] in methods.values()
        ),
        "reference spp method",
    )
    families = {e["parent"]: e["family"] for e in run["cases"]}
    reduction = {}
    for file in ("summary.csv", "by-group.csv.gz"):
        for r in read_rows(REPORT / file):
            a, ref, s, scope, g = (r[k] for k in ("arm", "reference", "spp", "scope", "group"))
            key = ref, s, scope, g, a
            obs = [
                e
                for e in run["cases"]
                if (s == "0" or int(s) == e["spp"]) and (scope == "all" or e[scope] == g)
            ]
            check(
                key not in reduction
                and len(obs) == int(r["observations"])
                and len({e["parent"] for e in obs}) == int(r["parents"]),
                key,
            )
            values = np.stack([x[e["case"], ref, a] for e in obs])
            numbers = np.array([float(r[m]) for m in METRICS])
            check(np.allclose(values.mean(0), numbers, rtol=1e-12, atol=1e-12), key)
            sums = dict(zip(METRICS, values.sum(0)))
            for k, v in r.items():
                if k.startswith("total_"):
                    close(v, sums[k[6:]])
            close(r["lost_rate"], sums["lost_highlights"] / sums["eligible_highlights"])
            for sign in ("pos", "neg"):
                pixels = len(obs) * 65536
                eligible = sums["raw_" + sign]
                for kind in ("new", "corrected", "overcorrected", "persistent", "output"):
                    label = kind + "_" + sign
                    den = {"new": pixels - eligible, "output": pixels}.get(kind, eligible)
                    close(r[label + "_per_mp"], sums[label] * 1e6 / pixels)
                    if den:
                        close(r[label + "_rate"], sums[label] / den)
                    else:
                        check(r[label + "_rate"] == "", label)
            reduction[key] = numbers
            if scope == "all":
                src = old.pop((ref, s, methods[a]))
                for k in (
                    "q",
                    "rgb_rmse",
                    "raw_rgb_rmse",
                    "dim_rmse",
                    "highlight_rmse",
                    "dim_bias",
                    "highlight_bias",
                    "lost_highlights",
                ):
                    close(src[k], r[k])
                    counts["E06_means"] += 1
    check(len(reduction) == 31 * 3 * 3 * 33 and not old, "summary coverage")
    counts["summaries"] = len(reduction)
    seen = set()
    for r in read_rows(REPORT / "group-effects.csv.gz"):
        ref, s, scope, g, a, b = (
            r[k] for k in ("reference", "spp", "scope", "group", "candidate", "baseline")
        )
        key = ref, s, scope, g
        check((key, a, b) not in seen and (a, b) in pairs and scope != "all", (key, a, b))
        seen.add((key, a, b))
        d = reduction[key + (a,)] - reduction[key + (b,)]
        check(np.allclose(d[: len(PAIRED)], [float(r[k]) for k in PAIRED], atol=1e-12, rtol=0), key)
    check(len(seen) == 30 * 3 * 3 * len(pairs), "paired group coverage")
    counts["group_pairs"] = len(seen)
    rng = np.random.default_rng(74005)
    draws = rng.choice(20, (10000, 20), replace=True)
    parents = sorted(families)
    seen.clear()
    for r in read_rows(REPORT / "map-summary.csv"):
        key = tuple(r[k] for k in ("reference", "spp", "scope", "group"))
        ref, s, scope, g = key
        subset = [
            p
            for p in parents
            if scope == "all"
            or (scope == "family" and families[p] == g)
            or (scope == "parent" and p == g)
        ]
        v = np.array(
            [
                [
                    fsum(
                        maps[e["case"], ref, m]
                        for e in run["cases"]
                        if e["parent"] == p and (s == "0" or e["spp"] == int(s))
                    )
                    / (6 if s == "0" else 3)
                    for m in MAPS
                ]
                for p in subset
            ]
        )
        d = v[:, 1] - v[:, 0]
        close(r["firefly"], v[:, 0].mean())
        close(r["pooled"], v[:, 1].mean())
        close(r["delta"], d.mean())
        close(r["wins"], (d > EPS).sum())
        close(r["losses"], (d < -EPS).sum())
        if scope == "all":
            lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
            close(r["lo"], lo)
            close(r["hi"], hi)
        check(key not in seen, key)
        seen.add(key)
    check(len(seen) == 279, "Map summary")
    counts["map_groups"] = len(seen)
    return reduction, parents, pairs, draws


def verify_effects(reduction, parents, pairs, draws, counts):
    """Check published effects and reference sensitivity against independent reductions."""
    values = {}
    for r in read_rows(REPORT / "effects.csv"):
        key = tuple(r[k] for k in ("spp", "candidate", "baseline", "metric"))
        s, a, b, m = key
        ref = r["reference"]
        k = PAIRED.index(m)
        check((a, b) in pairs and (key, ref) not in values, key)
        x, y = (
            np.array([reduction[ref, s, "parent", p, arm][k] for p in parents]) for arm in (a, b)
        )
        d = x - y
        diff = d.mean()
        close(r["candidate_mean"], x.mean())
        close(r["baseline_mean"], y.mean())
        close(r["delta"], diff)
        close(r["min_delta"], d.min())
        close(r["max_delta"], d.max())
        check(
            parents[d.argmin()] == r["min_parent"] and parents[d.argmax()] == r["max_parent"], key
        )
        if m not in SIGNED:
            v = d if m in HIGHER else -d
            close(r["wins"], (v > EPS).sum())
            close(r["losses"], (v < -EPS).sum())
            close(r["ties"], (abs(v) <= EPS).sum())
        lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
        close(r["lo_delta"], lo)
        close(r["hi_delta"], hi)
        if m not in SIGNED + HIGHER and y.mean():
            close(r["gain_pct"], 100 * (1 - x.mean() / y.mean()), 1e-8)
            den = y[draws].mean(1)
            if den.min() > 0:
                g = 100 * (1 - x[draws].mean(1) / den)
                lo, hi = np.percentile(g, [2.5, 97.5])
                close(r["lo_gain"], lo, 1e-8)
                close(r["hi_gain"], hi, 1e-8)
            else:
                check(not r["lo_gain"] and not r["hi_gain"], key)
        values[key, ref] = float(r["delta"])
    counts["effects"] = len(values)
    check(len(values) == 9 * len(PAIRED) * len(pairs), "Effect coverage")
    for r in read_rows(REPORT / "reference-sensitivity.csv"):
        key = tuple(r[k] for k in ("spp", "candidate", "baseline", "metric"))
        d = [values.pop((key, ref)) for ref in REFS]
        check(d == [float(r[ref]) for ref in REFS], key)
        check(
            str(min(d) < -EPS and max(d) > EPS) == r["reversal"]
            and str(min(d) < 0 < max(d)) == r["strict_reversal"],
            key,
        )
        counts["reference_checks"] += 1
    check(not values, "Missing sensitivity")
    print("Verified independent paired bootstrap and reference checks", flush=True)


def verify_figures(run, reduction, parents, counts):
    """Recreate scene rankings and compare each exported crop to its source pixels."""
    meta = read_json(REPORT / "figures.json")
    verify(REPORT / "crops.csv", meta["crops_sha256"])
    names = {p.name for p in REPORT.glob("*-pooled.png")} | {"frozen-firefly.png"}
    check(set(meta["figures"]) == names and len(names) == 4, "Figure roster")
    seen = set()
    for r in read_rows(REPORT / "crops.csv"):
        path = REPORT / r["filename"]
        verify(path, meta["figures"][path.name])
        model, w = r["model"], r["weight"]

        def delta(p):
            """Compute the weighted minus scalar score used to rank this scene."""
            return (
                reduction["mean", "0", "parent", p, model + "/" + w][0]
                - reduction["mean", "0", "parent", p, model + "/scalar"][0]
            )

        ranked = sorted(parents, key=lambda p: (delta(p), p))
        row = int(r["row"])
        rank = int(r["rank"])
        check((path.name, row) not in seen and row in (1, 2, 3), "Repeated crop")
        seen.add((path.name, row))
        check(
            r["parent"] == ranked[rank - 1] and r["case"] == r["parent"] + "/08spp-r1", "Crop case"
        )
        if model in ("frozen", "1k-spatial"):
            check(
                rank == [1, 10, 20][row - 1]
                and w == ("firefly" if model == "frozen" else "pooled"),
                "Rank",
            )
        else:
            check(
                r["parent"] == ["media-haze", "media-mist", "glossy-pinball"][row - 1]
                and w == "pooled",
                "Scene",
            )
        close(r["delta_q"], delta(r["parent"]))
        e = next(e for e in run["cases"] if e["case"] == r["case"])
        data, targets = load(e, run["scenes"])
        t = targets["mean"]
        folder = ROOT6 / model / "locked" / e["case"]
        info = {v["method"]: v for v in read_json(folder / "record.json")["results"]}
        images = [data["beauty"]]
        with np.load(folder / "arrays.npz", allow_pickle=False) as z:
            for solver in ("single", "scalar", w):
                method = next(
                    m["method"] for m in run["methods"] if m["arm"] == model + "/" + solver
                )
                images.append(z[info[method]["array"]])
        images.append(t)
        # Recover the crop from linear pixels before any display compression. The largest absolute
        # change selects the location, while its sign tells which method improved.
        diff = np.diff([np.sum((im - t) * LUMA, axis=2) ** 2 for im in images[2:4]], axis=0)[0]
        y, x = np.unravel_index(np.argmax(abs(diff)), diff.shape)
        x0, y0 = [min(192, max(int(v) - 32, 0)) for v in (x, y)]
        check(
            [x, y, x0, y0] == [int(r[k]) for k in ("peak_x", "peak_y", "x0", "y0")],
            "Crop coordinates",
        )
        close(diff[y, x], r["peak_delta_squared"])
        sy = int(r["raster_y"])
        with Image.open(path) as img:
            raster = np.asarray(img.convert("RGB"))
        for a, sx, k in zip(
            images,
            meta["raster_x"],
            ["raw", "single", "scalar", "weighted", "reference"],
            strict=True,
        ):
            close(a[y, x].astype(float) @ LUMA, r[k + "_peak_y"])
            crop = np.maximum(a[y0 : y0 + 64, x0 : x0 + 64].astype(float), 0)
            v = crop / (1 + crop)
            code = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
            pixels = np.round(255 * code).astype(np.uint8)
            check(digest(pixels) == r[k + "_crop_sha256"], "Crop digest")
            check(
                np.array_equal(
                    raster[sy : sy + 256, sx : sx + 256], pixels.repeat(4, 0).repeat(4, 1)
                ),
                "PNG bytes",
            )
            counts["tiles"] += 1
    check(len(seen) == 12 and counts["tiles"] == 60, "Crop coverage")
    counts["crops"] = len(seen)


def main():
    """Check coverage, paired estimates and figure evidence against the frozen plan."""
    run = read_plan()
    coverage = read_json(REPORT / "coverage.json")
    for name, h in coverage["hashes"].items():
        verify(REPORT / name, h)
    check(max(coverage["historical_max_abs_delta"].values()) < 1e-12, "Historical parity")
    x, maps, counts = validate_csv(run)
    print("Re-read scores", counts, flush=True)
    reduced, parents, pairs, draws = verify_reductions(run, x, maps, counts)
    print("Rebuilt reductions", counts, flush=True)
    verify_effects(reduced, parents, pairs, draws, counts)
    verify_figures(run, reduced, parents, counts)
    resume = read_json(REPORT / "resume.json")
    check(resume["continuous"] == resume["resumed"] and resume["scores"] == 99, "Resume")
    replay = read_json(REPORT / "replay.json")
    verify(source_file("e08_replay.py"), replay["source"])
    check(
        replay["plan"] == resume["plan"] == coverage["plan"] == sha256(RUN)
        and replay["scores"] == counts["scores"]
        and replay["arrays"] == coverage["predictions"]
        and replay["correlations"] == counts["maps"],
        "Replay",
    )
    write_json(
        REPORT / "verification.json",
        dict(
            counts=counts,
            plan=sha256(RUN),
            coverage=sha256(REPORT / "coverage.json"),
            figures=sha256(REPORT / "figures.json"),
            replay=sha256(REPORT / "replay.json"),
            source=sha256(Path(__file__)),
        ),
    )
    print("Verification passed", counts, clock_info(run), flush=True)


if __name__ == "__main__":
    main()
