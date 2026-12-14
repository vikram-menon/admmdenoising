"""Complete-block reductions for the three E03 report namespaces."""

import csv
from collections import defaultdict
from itertools import groupby
from statistics import fmean

from .score import read_table, write_table


class CsvSink:
    """Stream large result sets to an atomic target."""

    def __init__(self, path):
        """Prepare a temporary output stream for this result table."""
        self.path = path
        self.temp = path.with_suffix(".tmp")
        self.out = self.temp.open("w", encoding="utf-8", newline="")
        self.count = 0

    def add(self, row):
        """Use the first record to establish column order and count appended cases."""
        if not self.count:
            self.writer = csv.DictWriter(self.out, list(row), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerow(row)
        self.count += 1

    def finish(self):
        """Publish the completed CSV and report its row count."""
        self.out.close()
        self.temp.replace(self.path)
        return self.count


METRICS = (
    "q",
    "rgb_rmse",
    "raw_rgb_rmse",
    "dim_rmse",
    "dim_bias",
    "dim_low_variance_rmse",
    "dim_low_variance_bias",
    "highlight_rmse",
    "highlight_bias",
    "bright_outliers",
    "new_positive",
    "surviving",
    "new_negative",
    "negative_overshoot",
    "negative_to_positive",
    "lost_highlights",
    "total_seconds",
)
REGIONAL = (
    "dim_rmse",
    "dim_low_variance_rmse",
    "highlight_rmse",
    "bright_outliers",
    "new_positive",
    "lost_highlights",
)


def take(row, *columns):
    """Select the columns required for a comparison record."""
    return {k: row[k] for k in columns}


def sign(delta):
    """Classify an error change with a small tolerance for ties."""
    return (delta > 1e-7) - (delta < -1e-7)


def mean_by_case(rows, metric):
    # Only called on complete balanced strata. A nested mean also handles an empty regional mask.
    """Average observations within sample budgets and parent scenes."""
    strata = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[metric] not in ("", None):
            strata[r["layout"]][r["spp"]].append(float(r[metric]))
    return fmean(fmean(fmean(v) for v in s.values()) for s in strata.values()) if strata else None


def make_groups(rows):
    """Group aligned observations by the reporting variables."""
    groups = defaultdict(list)
    for r in rows:
        for key in (
            ("all", "all"),
            (r["family"], "all"),
            ("all", r["spp"]),
            (r["family"], r["spp"]),
        ):
            groups[key].append(r)
    return groups


def shuffles(table, section):
    """Combine repeated shuffle controls without treating them as new scenes."""
    if section == "strength":
        return {}
    batches = defaultdict(list)
    for key in list(table):
        if "shuffle-" in key and "sparse" not in key:
            seed = next(str(s) for s in range(12026, 12031) if str(s) in key)
            batches[key.replace(seed, "mean")].append(key)
    for label, names in batches.items():
        assert len(names) == 5
        rows = [table[n] for n in names]
        assert len({r["raw_rgb_rmse"] for r in rows}) == 1
        table[label] = {
            **rows[0],
            "control": label,
            **{k: fmean(r[k] for r in rows) for k in METRICS if k != "raw_rgb_rmse"},
        }
    return batches


def contrasts(section, name):
    """Explicit baseline names. Derived shuffle means are descriptive controls."""
    if section == "strength":
        if name.startswith("direct"):
            return ["direct-c0"] if name != "direct-c0" else []
        c = name.split("-")[1]
        bs = [f"w0-{c}", f"direct-{c}", "w0-c0"]
    if section == "conditioning":
        c, w = name.split("_")
        bs = [c + "_direct", c + "_scalar"]
        if "shuffle" not in w:
            bs.append("uniform_" + w)
        if c.startswith("inverse"):
            bs.append(c.replace("inverse", "positive") + "_" + w)
        if "equal" in c:
            bs.append(c.replace("-equal", "") + "_" + w)
        if "shuffle" in c:
            bs.append(c.split("-shuffle")[0] + "_" + w)
        if "shuffle" in w:
            bs.append(c + "_firefly")
    if section == "estimators":
        bs = ["scalar", "firefly", "direct"]
        if name == "dark-deficit":
            bs.append("pooled-relative")
        if name == "ess":
            bs.extend(["variance", "relative-variance"])
        if name == "firefly-times-disagreement":
            bs.append("disagreement")
        if name == "split-advantage":
            bs.extend(["scalar-plus2", "firefly-plus2"])
        if name.startswith("rank-"):
            bs.extend(["shuffle-mean", name[5:]])
        if name.startswith(("sparse-centered", "sparse-one-sided")):
            p = name.split("-")[-1]
            bs.extend(["sparse-mean-" + p, "sparse-centered-" + p, "shuffle-" + name])
        if name == "firefly":
            bs.append("shuffle-mean")
    if section == "oracle":
        bs = ["scalar", "firefly", "direct"]
        if name == "firefly":
            bs.append("shuffle-mean")
        if name in ("raw-error", "advantage"):
            bs.extend(["raw-error", name + "-shuffle-mean", "rank-" + name])
        if name.startswith("reverse-"):
            bs.append(name[15:] if name.startswith("reverse-native-") else "rank-" + name[8:])
        if name.startswith("rank-"):
            bs.extend(["shuffle-mean", "rank-raw-error"])
    return list(dict.fromkeys(b for b in bs if b != name))


def load_blocks(root):
    """Index per-case results by comparison group and method."""
    blocks = defaultdict(lambda: defaultdict(dict))
    for r in read_table(root / "per-case.csv"):
        assert r["status"] == "ok" and r["zero_raw_error"] == "False"
        for k in METRICS:
            r[k] = float(r[k])
        table = blocks[r["section"], r["split"], r["setting"], r["reference"]][r["case"]]
        assert r["control"] not in table
        table[r["control"]] = r
    return blocks


def gains(pairs):
    # Full Cartesian coverage is verified before using the equal-weight reduction.
    """Calculate paired changes and relative gains over the supplied observations."""
    a = [r[0] for r in pairs]
    b = [r[1] for r in pairs]
    delta = [u["q"] - v["q"] for u, v in pairs]
    worst = max(range(len(delta)), key=delta.__getitem__)
    wins, losses = sum(sign(x) < 0 for x in delta), sum(sign(x) > 0 for x in delta)
    by_parent = defaultdict(list)
    for r, d in zip(a, delta):
        by_parent[r["layout"]].append(d)
    result = dict(
        n=len(a),
        wins=wins,
        ties=len(a) - wins - losses,
        losses=losses,
        worst_case=a[worst]["case"],
        worst_delta_q=delta[worst],
        parent_min=min(map(fmean, by_parent.values())),
        parent_max=max(map(fmean, by_parent.values())),
    )
    for metric in ("q", "rgb_rmse", *REGIONAL):
        x, y = (fmean(r[metric] for r in rows) for rows in (a, b))
        result["delta_" + metric] = x - y
        if metric in ("q", "rgb_rmse"):
            result["candidate_" + metric], result["baseline_" + metric] = x, y
            result["gain_pct_" + metric] = 100 * (1 - x / y) if y else None
    return result


def pair_case(meta, a, b):
    """Retain the candidate and baseline fields needed to audit one comparison."""
    return {
        **meta,
        "case": a["case"],
        "layout": a["layout"],
        "spp": a["spp"],
        "raw_rgb_rmse": a["raw_rgb_rmse"],
        "q": a["q"],
        "baseline_q": b["q"],
        "rgb_rmse": a["rgb_rmse"],
        "baseline_rgb_rmse": b["rgb_rmse"],
        **{"delta_" + k: a[k] - b[k] for k in ("q", "rgb_rmse", *REGIONAL)},
    }


def analysis(root, selections):
    """Reduce complete observation blocks and report matched estimator effects."""
    blocks = load_blocks(root)
    sinks = {
        k: CsvSink(root / (k + ".csv")) for k in ("paired", "gains", "summary", "shuffle-range")
    }
    grids, sens = [], defaultdict(dict)
    pairs_expected = 0
    for (section, split, sid, ref), by_case in sorted(blocks.items()):
        expected = 18 if split == "development" else 12
        assert len(by_case) == expected
        for table in by_case.values():
            batches = shuffles(table, section)
        names = sorted(table)
        # Require the same columns for every case before comparing estimators. A failure on one
        # hard frame must not change a method's evaluation set.
        assert all(sorted(t) == names for t in by_case.values())
        info = dict(section=section, split=split, setting=sid, reference=ref)
        for name in names:
            rows = [t[name] for t in by_case.values()]
            r = rows[0]
            groups = make_groups(rows)
            chosen = False
            if section in ("estimators", "strength"):
                lock = selections[section][sid]
                chosen = name == lock["winner"]
                if split == "development" and ref == "A" and name in lock["measurements"]:
                    assert abs(mean_by_case(rows, "q") - lock["measurements"][name]["q"]) < 1e-14
            elif section == "conditioning":
                chosen = any(
                    name == order[0]
                    for order in selections[section][sid]["rank_by_solver"].values()
                )
            meta = dict(**info, control=name)
            for (family, spp), sub in groups.items():
                n = len(sub)
                assert (
                    n
                    == (
                        3
                        if family == "all" and split == "development"
                        else 2
                        if family == "all"
                        else 1
                    )
                    * (2 if spp == "all" else 1)
                    * 3
                )
                summary = dict(
                    **meta,
                    family=family,
                    spp=spp,
                    n=n,
                    locked=chosen,
                    **take(
                        r,
                        "model",
                        "k",
                        "rho",
                        "sigma_255",
                        "step",
                        "calls",
                        "alpha_w",
                        "alpha_c",
                        "uses_reference",
                        "map_reference",
                    ),
                    **{k: fmean(s[k] for s in sub) for k in METRICS},
                )
                assert abs(summary["q"] - mean_by_case(sub, "q")) < 1e-14
                sinks["summary"].add(summary)
                if name in batches:
                    cells = {
                        k: [
                            fmean(by_case[row["case"]][key][k] for row in sub)
                            for key in batches[name]
                        ]
                        for k in (
                            "q",
                            "rgb_rmse",
                            "dim_rmse",
                            "dim_low_variance_rmse",
                            "highlight_rmse",
                        )
                    }
                    spread = {
                        k + "_" + kind: func(values)
                        for k, values in cells.items()
                        for kind, func in (("mean", fmean), ("min", min), ("max", max))
                    }
                    sinks["shuffle-range"].add(dict(**meta, family=family, spp=spp, **spread))
                if section == "strength" and name.startswith("w"):
                    w, c = name.split("-")

                    def at(m):
                        """Average this method's relative error over the selected cases."""
                        return fmean(by_case[row["case"]][m]["q"] for row in sub)

                    local = at("w0-" + c)
                    # Subtract both single-factor effects and restore the shared baseline. The
                    # remainder measures how weighting and conditioning interact.
                    inter = summary["q"] - local - at(w + "-c0") + at("w0-c0")
                    end = at("w0.9-" + c) - local
                    report = {**summary, "interaction": inter, "delta_q_w09_minus_w0": end}
                    for label, control in (("scalar", "w0-" + c), ("direct", "direct-" + c)):
                        changes = gains([(s, by_case[s["case"]][control]) for s in sub])
                        report.update(
                            {
                                k + "_vs_" + label: changes[k]
                                for k in (
                                    "delta_q",
                                    "gain_pct_q",
                                    "wins",
                                    "ties",
                                    "losses",
                                    "delta_rgb_rmse",
                                )
                            }
                        )
                    grids.append(report)
            for base in contrasts(section, name):
                contrast = {**meta, "baseline": base}
                pairs_expected += expected
                for a in rows:
                    b = by_case[a["case"]][base]
                    assert (
                        a["raw_rgb_rmse"] == b["raw_rgb_rmse"] and a["reference"] == b["reference"]
                    )
                    sinks["paired"].add(pair_case(contrast, a, b))
                for (family, spp), sub in groups.items():
                    result = gains([(a, by_case[a["case"]][base]) for a in sub])
                    sinks["gains"].add(dict(**contrast, family=family, spp=spp, **result))
                    sig = (section, split, sid, name, base, family, spp)
                    sens[sig][ref] = result["delta_q"]
    counts = {k: v.finish() for k, v in sinks.items()}
    assert counts["paired"] == pairs_expected
    if grids:
        group = lambda g: (g["setting"], g["reference"], g["family"], g["spp"], g["alpha_c"])
        signs = {(g["split"], group(g)): sign(g["delta_q_w09_minus_w0"]) for g in grids}
        for g in grids:
            a, b = (signs.get((s, group(g))) for s in ("development", "legacy"))
            g["endpoint_direction_changed"] = a != b if a is not None and b is not None else None
        write_table(root / "strength-grid.csv", grids)
    sensitivity = []
    for (sec, split, sid, name, base, fam, spp), vals in sens.items():
        assert set(vals) == ({"A", "B"} if sec == "oracle" else {"A", "B", "mean-AB"})
        sensitivity.append(
            dict(
                section=sec,
                split=split,
                setting=sid,
                control=name,
                baseline=base,
                family=fam,
                spp=spp,
                **vals,
                changed=len(set(map(sign, vals.values()))) > 1,
            )
        )
    write_table(root / "reference-sensitivity.csv", sensitivity)
    return counts
