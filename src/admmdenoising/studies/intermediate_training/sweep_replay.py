"""Independent score-table replay. No imports of grid construction or analysis functions."""

import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .data import check, immutable, read_json, read_rows, sha256, verify
from .sweep_design import OUT, PLAN, WORK, clock, original

SEEDS = ("62026", "62027", "62028")
REFS = ("mean", "A", "B")
GROUPS = ("RU", "RS", "MU", "MS")
EFFECT = ("q_delta", "rgb_delta", "q_gain", "rgb_gain")
FIELDS = (
    "q",
    "rgb_rmse",
    "luminance_rmse",
    "luminance_bias",
    "dim_rmse",
    "dim_bias",
    "highlight_mae",
    "highlight_rmse",
    "highlight_bias",
    "ssim",
    "psnr_db",
    "persistent_pos",
    "new_pos",
    "persistent_neg",
    "new_neg",
    "lost_highlights",
    "excess_pos",
    "excess_neg",
    "new_excess_pos",
    "new_excess_neg",
    "output_pos",
    "output_neg",
    "corrected_neg",
    "corrected_pos",
    "overcorrected_neg",
    "overcorrected_pos",
    "raw_pos",
    "raw_neg",
    "eligible_new_pos",
    "eligible_new_neg",
    "eligible_highlights",
    "total_s",
)
DEN = {
    "lost_highlights": "eligible_highlights",
    "new_pos": "eligible_new_pos",
    "new_neg": "eligible_new_neg",
    "persistent_neg": "raw_neg",
    "persistent_pos": "raw_pos",
}
DRAWS = np.random.default_rng(74009).choice(10, (10000, 10), replace=True)
FREQ = np.column_stack([(DRAWS == j).sum(axis=1) for j in range(10)]) / 10.0
ERR = Counter()
TOL = 1e-7


def near(a, b, label):
    """Check independently calculated numbers with a field-specific failure label."""
    x, y = float(a), float(b)
    diff = abs(x - y)
    ERR[label] = max(ERR[label], diff)
    check(diff <= 2e-11 * max(1, abs(y)), (label, x, y))


def directions(v, higher=False):
    """Recount wins and losses with the metric's preferred direction."""
    a = -np.asarray(v) if higher else np.asarray(v)
    return (np.sum(a < -TOL), np.sum(abs(a) <= TOL), np.sum(a > TOL))


def value(x):
    """Last axes are methods, then metrics. No production gain or interaction functions."""
    a, b = x[..., 0, :2], x[..., 1, :2]
    d = b - a
    g = -100 * d / a
    if x.shape[-2] == 4:
        u, v = x[..., 2, :2], x[..., 3, :2]
        d = (u - v) - (a - b)
        g = 100 * ((u - v) / u) - g
    return np.concatenate((d, g), axis=-1)


def method(r):
    """Reconstruct an operand key from archived solver and training fields."""
    dist = {"mixed": "M", "raw-only": "R"}[r["distribution"]]
    arm = {"spatial": "S", "uniform": "U"}[r["conditioning"]]
    mode = dict(single="O", scalar="S", firefly="F", pooled="P", **{"fire-shuffled": "H"})[
        r["solver"]
    ]
    return dist + arm + "/" + mode + ("" if mode == "O" else f"@{float(r['rho']):g}")


def method_order(label):
    """Decode a comparison label into ordered baseline and candidate methods."""
    pol, group, op = label.split("/")
    if "-" in group:
        g, h = group.split("-")
        if "-" not in op:
            return [(h, op), (g, op)]
        a, b = op.split("-")
        return [(h, b), (h, a), (g, b), (g, a)]
    a, b = op.split("-")
    return [(group, "historical" + a if b == "historical" else b), (group, a)]


class Replay:
    """Reconstruct the supplementary analysis from exported scores alone."""

    def __init__(self, dest):
        """Read the plan and allocate independent method and fold lookups."""
        self.dest = dest
        plan = read_json(dest / "plan.json")["policy"]
        self.info = read_json(dest / "summary.json")
        for f, h in self.info["files"].items():
            verify(dest / f, h)
        for f, h in plan["inputs"].items():
            verify(OUT / f / "checks.json", h)
        self.c = plan["centers"]
        self.shuffle = plan["shuffle"]
        self.dev = read_json(OUT / "run.json")["entries"]
        self.cases = [r["case"] for r in self.dev]
        self.parents = sorted(set(r["parent"] for r in self.dev))
        self.case_p = [r["parent"] for r in self.dev]
        self.index = {p: [i for i, t in enumerate(self.case_p) if t == p] for p in self.parents}
        self.raw = {}
        self.fit = {}
        self.count = Counter()
        self.load()
        if self.c:
            self.select()
        self.terms = {}
        self.check_assignment()

    def rows(self, file):
        """Stream a named table from this analysis directory."""
        n = 0
        for r in read_rows(self.dest / file):
            n += 1
            yield r
        check(n == self.info["rows"][file], file)

    def load(self):
        """Index controls and sweep scores by their original case and fit keys."""
        seen = set()
        maps, donor, shuf = {}, {}, {}
        for label in ["controls", *map(str, self.c), *(["shuffle"] if self.shuffle else [])]:
            if label == "controls":
                path = OUT / "controls.csv.gz"
                check(
                    list(read_rows(path)) == list(read_rows(original("artifact-metrics.csv.gz"))),
                    path,
                )
            else:
                path = OUT / label / "per-case.csv.gz"
                verified = read_json(path.parent / "checks.json")
                verify(path, verified["tables"][path.name])
                check(
                    verified["predictions"]
                    == verified["unique_keys"]
                    == (900 if label == "shuffle" else 2160)
                    and verified["verified_reference_scores"] == verified["predictions"] * 3,
                    label,
                )
            for r in read_rows(path):
                m = method(r)
                ix = (
                    self.cases.index(r["case"]),
                    SEEDS.index(r["training_seed"]),
                    REFS.index(r["reference"]),
                )
                sid = r.get("shuffle_seed", "")
                check((ix, sid, m) not in seen and r["split"] == "dev-v2", (ix, m, sid))
                seen.add((ix, sid, m))
                source = (ix[0], ix[1], m[:2])
                if label == "controls" and m.endswith("/O"):
                    maps[source] = (
                        r["input_digest"],
                        r["checkpoint"],
                        r["c_sha256"],
                        r["prediction_sha256"],
                    )
                if label != "controls":
                    check(
                        maps[source]
                        == (r["input_digest"], r["checkpoint"], r["c_sha256"], r["direct_sha256"]),
                        source,
                    )
                    check(
                        float(r["w_min"]) > 0 and abs(float(r["w_mean"]) - float(r["rho"])) < 1e-6,
                        (source, m),
                    )
                    if m.startswith("MS/F@"):
                        donor[source, float(r["rho"])] = (r["w_sha256"], r["histogram_sha256"])
                    if label == "shuffle":
                        check(
                            donor[source, float(r["rho"])]
                            == (r["donor_sha256"], r["histogram_sha256"]),
                            m,
                        )
                near(r["q"], float(r["rgb_rmse"]) / float(r["raw_rgb_rmse"]), "per-case q")
                values = np.array([float(r[f]) for f in FIELDS])
                if sid:
                    check(int(sid) in range(12026, 12031), sid)
                    shuf.setdefault((ix, m), []).append(values)
                else:
                    if m not in self.raw:
                        self.raw[m] = np.full((60, 3, 3, len(FIELDS)), np.nan)
                    self.raw[m][ix] = values
        for (ix, m), values in shuf.items():
            check(len(values) == 5, (ix, m))
            if m not in self.raw:
                self.raw[m] = np.full((60, 3, 3, len(FIELDS)), np.nan)
            self.raw[m][ix] = sum(values) / 5
        check(
            len(self.raw) == 12 + 12 * len(self.c) + int(self.shuffle)
            and all(np.isfinite(a).all() for a in self.raw.values()),
            "Score completeness",
        )
        self.count["all_input_scores_including_controls"] = len(seen)
        self.count["matched_direct_calls"] = len(maps)
        self.count["shuffle_score_groups"] = len(shuf)

    def select(self):
        """Recreate full and held-out decisions and check all recorded selections."""
        raw = defaultdict(dict)
        for file in ("selection-folds.csv.gz", "selection-diagnostics.csv.gz"):
            for r in self.rows(file):
                key = r["excluded"], r["group"], r["solver"], r["held"]
                check(float(r["rho"]) not in raw[key], key)
                raw[key][float(r["rho"])] = r
        for omitted in ("all", *SEEDS, *self.parents):
            idx = [i for i, s in enumerate(SEEDS) if s != omitted]
            for g, mode, held in product(
                GROUPS, "SFP", ["none"] + [p for p in self.parents if p != omitted]
            ):
                k = omitted, g, mode, held
                rows = raw[k]
                check(set(rows) == set(self.c), k)
                parents = [p for p in self.parents if p not in (held, omitted)]
                cases = [i for i, p in enumerate(self.case_p) if p in parents]
                vals = {}
                for rho, r in rows.items():
                    check(
                        r["training_parents"].split("|") == parents
                        and r["training_seeds"].split("|") == [SEEDS[i] for i in idx],
                        k,
                    )
                    v = self.raw[f"{g}/{mode}@{rho:g}"][cases][:, idx, 0]
                    q, t = v[..., 0].mean(), v[..., -1].mean()
                    near(r["q"], q, "selection q")
                    near(r["cost_s"], t, "selection time")
                    vals[rho] = q, t
                minimum = min(v[0] for v in vals.values())
                tied = [rho for rho, (q, t) in vals.items() if abs(q - minimum) <= TOL]
                chosen = min(tied, key=lambda a: (vals[a][1], str(a)))
                check(
                    [rho for rho, r in rows.items() if r["selected"] == "True"] == [chosen]
                    and set(tied) == {rho for rho, r in rows.items() if r["tie_set"] == "True"},
                    k,
                )
                self.fit[k] = chosen
                self.count["selection_ties"] += int(len(tied) > 1)
        check(set(self.fit) == set(raw), "Fold coverage")
        self.count["independent_fits"] = len(self.fit)
        self.count["full_excluded_parent_fits"] = 120
        for r in self.rows("selection.csv"):
            g, m = r["group"], r["solver"]
            vals = [self.fit["all", g, m, p] for p in self.parents]
            pick = self.fit["all", g, m, "none"]
            check(
                float(r["rho"]) == pick
                and all(int(r["folds_" + str(c)]) == vals.count(c) for c in self.c)
                and int(r["folds_agree"]) == vals.count(pick),
                r,
            )
            near(r["fold_sd"], np.std(vals, ddof=1), "fold SD")

    def names(self, label, p, omitted="all"):
        """Resolve the required methods for one scene and optional omission."""
        pol = label.split("/")[0]
        out = []
        for g, m in method_order(label):
            if m == "O":
                out.append(g + "/O")
                continue
            if pol == "historical" or m.startswith("historical"):
                rho = 1
            elif pol.startswith("fixed-"):
                rho = float(pol[6:])
            elif pol == "shuffle":
                rho = self.fit["all", "MS", "S", "none"]
            else:
                rho = self.fit[
                    omitted,
                    g,
                    "S" if pol.endswith("matched") else m,
                    p if "held" in pol else "none",
                ]
            out.append(f"{g}/{m[-1]}@{rho:g}")
        return out

    def check_assignment(self):
        """Check that every exported operand uses its independently chosen setting."""
        for r in self.rows("assignments.csv.gz"):
            name, p = r["contrast"], r["parent"]
            expected = self.names(name, p)
            labels = [r[k] for k in ("base", "candidate", "base2", "candidate2") if r[k]]
            check(labels == expected and (name, p) not in self.terms, (name, p, labels, expected))
            self.terms[name, p] = labels
        self.labels = sorted(set(k for k, p in self.terms))
        check(
            len(self.terms) == len(self.labels) * 10 == 10 * self.info["contrasts"], "Assignments"
        )
        self.count["parent_assignments"] = len(self.terms)
        for k in self.labels:
            self.count["held_assignments"] += int(k.startswith("held-")) * 10

    def arrays(self, label, omitted="all", refit=False):
        # Independently join score rows by observation, preserving seed and reference.
        """Stack the matched scores with explicit scene, repeat, fit and reference axes."""
        seeds = [i for i, s in enumerate(SEEDS) if s != omitted]
        parts = []
        for p in self.parents:
            if p == omitted:
                continue
            methods = self.names(label, p, omitted) if refit else self.terms[label, p]
            parts.append(np.stack([self.raw[m][self.index[p]][:, seeds] for m in methods], axis=3))
        return np.stack(parts)  # parent, repeat-with-spp, seed, ref, operand, metric

    def check_cases(self):
        """Verify the case differences against the reconstructed operands."""
        seen = set()
        current = None
        for r in self.rows("paired.csv.gz"):
            label = r["contrast"]
            if label != current:
                x = self.arrays(label)
                z = x[..., 1, :2] - x[..., 0, :2]
                if x.shape[-2] == 4:
                    z = z + x[..., 2, :2] - x[..., 3, :2]
                flat = z.reshape(60, 3, 3, 2)
                current = label
            ix = (
                self.cases.index(r["case"]),
                SEEDS.index(r["training_seed"]),
                REFS.index(r["reference"]),
            )
            check((label, ix) not in seen, label)
            seen.add((label, ix))
            near(r["q_delta"], flat[ix][0], "paired q")
            near(r["rgb_delta"], flat[ix][1], "paired rgb")
        check(len(seen) == 540 * len(self.labels), "Paired coverage")
        self.count["paired"] = len(seen)

    def check_effects(self):
        """Recompute aggregate effects, intervals and gaps between selection policies."""
        seen = set()
        primary = {r["contrast"]: r for r in self.rows("effects.csv")}
        check(set(primary) == set(self.labels), "Primary coverage")
        for file in ("effects-by-spp-reference.csv.gz", "seed-effects.csv.gz"):
            previous = None
            for r in self.rows(file):
                label = r["contrast"]
                if previous != label:
                    x = self.arrays(label)
                    previous = label
                seed = r["training_seed"]
                key = label, seed, r["reference"], r["spp"]
                check(key not in seen, key)
                seen.add(key)
                k = REFS.index(r["reference"])
                ss = [SEEDS.index(seed)] if seed != "mean" else [0, 1, 2]
                spp = r["spp"]
                select = {"both": slice(None), "8": slice(3), "32": slice(3, 6)}[spp]
                per_parent = x[:, select][:, :, ss, k, :, :2].mean(axis=(1, 2))
                v = per_parent.mean(0)
                for i, name in enumerate(("base", "candidate", "base2", "candidate2")[: len(v)]):
                    near(r[name + "_q"], v[i, 0], "operand q")
                    near(r[name + "_rgb"], v[i, 1], "operand rgb")
                if key[1:] == ("mean", "mean", "both"):
                    check(primary[label] == r, label)
                    draws = per_parent[DRAWS].mean(1)
                else:
                    draws = (FREQ @ per_parent.reshape(10, -1)).reshape(10000, len(v), 2)
                ci = np.quantile(value(draws), [0.025, 0.975], axis=0)
                for j, metric in enumerate(EFFECT):
                    near(r[metric], value(v)[j], "parent " + metric)
                    near(r[metric + "_lo"], ci[0, j], "bootstrap lower")
                    near(r[metric + "_hi"], ci[1, j], "bootstrap upper")
                    if seed == "mean":
                        high = len(v) == 4 or j >= 2
                        z = value(per_parent)[:, j]
                        check(
                            tuple(int(r[metric + "_" + k]) for k in ("wins", "ties", "losses"))
                            == directions(z, high),
                            key,
                        )
                        near(r[metric + "_worst"], z.min() if high else z.max(), "worst parent")
                        near(r[metric + "_parent_sd"], z.std(ddof=1), "parent SD")
                self.count["intervals"] += 4
        check(len(seen) == 12 * len(primary), "Effect coverage")
        self.count["comparisons_including_interactions"] = len(primary)
        self.count["interaction_rows"] = sum(
            1 for r in primary.values() if r["kind"].endswith("interaction")
        )
        if self.count["interaction_rows"]:
            check(
                [r for r in self.rows("interactions.csv")]
                == [r for r in primary.values() if r["kind"].endswith("interaction")],
                "Interactions",
            )
        for name in ("full-vs-held.csv",):
            if name in self.info["rows"]:
                for r in self.rows(name):
                    for m in EFFECT:
                        a, b = float(primary[r["contrast"]][m]), float(primary[r["full"]][m])
                        near(r[m + "_gap"], a - b, "held gap")
                        check(
                            (r[m + "_reversed"] == "True")
                            == (a * b < 0 and min(abs(a), abs(b)) > TOL),
                            m,
                        )

    def check_seeds(self):
        """Compare training-seed consistency with independently reduced effects."""
        previous = None
        for r in self.rows("seed-consistency.csv.gz"):
            if r["metric"] not in EFFECT:
                continue
            label = r["contrast"]
            if label != previous:
                x = self.arrays(label)
                previous = label
            k = REFS.index(r["reference"])
            sel = {"both": slice(None), "8": slice(3), "32": slice(3, 6)}[r["spp"]]
            v = x[:, sel, :, k, :, :2].mean(axis=(0, 1))
            j = EFFECT.index(r["metric"])
            z = value(v)[:, j]
            for s, t in zip(SEEDS, z, strict=True):
                near(r["seed_" + s], t, "seed effect")
            near(r["mean"], z.mean(), "seed mean")
            near(r["sample_sd"], z.std(ddof=1), "seed SD")
            check(
                tuple(int(r[f]) for f in ("wins", "ties", "losses"))
                == directions(z, v.shape[-2] == 4 or j >= 2),
                label,
            )
            self.count["seed_checks"] += 1

    def check_omissions(self):
        """Check omitted-seed and omitted-scene estimates and their ranges."""
        groups = defaultdict(list)
        previous = None
        for r in self.rows("omissions.csv.gz"):
            label = r["contrast"]
            if label != previous:
                full = value(self.arrays(label)[:, :, :, 0].mean(axis=(0, 1, 2)))
                previous = label
            omitted = r["unit"]
            # In the fixed analysis only the evaluation subset changes. The refit analysis also
            # repeats penalty selection without the omitted unit.
            v = self.arrays(label, omitted, r["mode"] == "refit")[:, :, :, 0].mean(axis=(0, 1, 2))
            for metric, b, a in zip(EFFECT, full, value(v), strict=True):
                near(r[metric], a, "deletion " + metric)
                check(
                    (r[metric + "_reversal"] == "True")
                    == (a * b < 0 and min(abs(a), abs(b)) > TOL),
                    label,
                )
            groups[label, r["mode"], r["omitted"]].append(r)
            self.count["omission_checks"] += 1
        for r in self.rows("ranges.csv.gz"):
            rows = groups[r["contrast"], r["mode"], r["omitted"]]
            check(len(rows) == (10 if r["omitted"] == "parent" else 3), "Omission count")
            for name in EFFECT:
                z = [float(v[name]) for v in rows]
                near(r[name + "_min"], min(z), "deletion min")
                near(r[name + "_max"], max(z), "deletion max")
                check(
                    r[name + "_reversals"]
                    == "|".join(v["unit"] for v in rows if v[name + "_reversal"] == "True"),
                    "Omission flags",
                )

    def check_artifacts(self):
        """Rebuild regional tradeoffs and joint wins from matched scores."""
        current = None
        for r in self.rows("artifact-effects.csv.gz"):
            name = r["contrast"]
            if current != name:
                x = self.arrays(name)
                current = name
            field = r["metric"].removesuffix("_rate")
            j = FIELDS.index(field)
            sel = {"both": slice(None), "8": slice(3), "32": slice(3, 6)}[r["spp"]]
            v = x[:, sel, :, REFS.index(r["reference"])]
            divisor = v.shape[2] if j >= 11 else np.prod(v.shape[:3])
            b, a = v[..., j].sum(axis=(0, 1, 2)) / divisor
            if field in DEN:
                n = v[..., FIELDS.index(DEN[field])].sum(axis=(0, 1, 2)) / v.shape[2]
                near(r["eligible"], n[0], "denominator")
                near(n[0], n[1], "eligible match")
                if r["metric"].endswith("_rate"):
                    b, a = b / n[0], a / n[1]
            near(r["candidate"], a, "artifact candidate")
            near(r["baseline"], b, "artifact base")
            near(r["delta"], a - b, "artifact delta")
            if b and r["change_pct"]:
                near(
                    r["change_pct"],
                    100 * (float(r["candidate"]) - float(r["baseline"])) / float(r["baseline"]),
                    "artifact percent",
                )
            self.count["artifact_effects"] += 1
        if "joint-parents.csv" in self.info["rows"]:
            outcomes = defaultdict(Counter)
            for r in self.rows("joint-parents.csv"):
                for code, col in (
                    ("baseline", "outcome"),
                    ("same_center_scalar", "same_center_outcome"),
                ):
                    case = self.index[r["parent"]]
                    w, b, o = [
                        self.raw[m][case, :, 0, 0].mean()
                        for m in [r["weighted"], r[code], r["weighted"][:2] + "/O"]
                    ]
                    outcome = (
                        "tie"
                        if min(abs(w - b), abs(w - o)) <= TOL
                        else {
                            (True, True): "both",
                            (True, False): "scalar_only",
                            (False, True): "once_only",
                            (False, False): "neither",
                        }[w < b, w < o]
                    )
                    check(r[col] == outcome, r)
                    outcomes[r["contrast"], col][outcome] += 1
                    self.count["joint_outcomes"] += 1
            for r in self.rows("joint.csv"):
                c = outcomes[r["contrast"], r["comparison"]]
                check(sum(c.values()) == 10 and all(int(r[k]) == v for k, v in c.items()), r)


def main(mode):
    """Run the independent table checks and bind the replay to the export digest."""
    start, cpu = time.perf_counter(), time.process_time()
    dest = OUT / mode if mode in ("analysis", "placement") else WORK / mode
    check(dest.parent in (WORK, OUT) and (dest / "summary.json").exists(), dest)
    job = Replay(dest)
    for name in (
        "check_cases",
        "check_effects",
        "check_seeds",
        "check_omissions",
        "check_artifacts",
    ):
        print(name, round(time.perf_counter() - start, 2), flush=True)
        getattr(job, name)()
    result = dict(
        counts=dict(job.count),
        worst_abs=dict(ERR),
        inputs=sha256(dest / "summary.json"),
        source=sha256(Path(__file__)),
    )
    p = dest / "replay.json"
    if p.exists():
        prior = read_json(p)
        check(all(prior[k] == v for k, v in result.items()), "Replay mismatch")
    else:
        immutable(
            p,
            dict(
                **result,
                elapsed=time.perf_counter() - start,
                cpu_s=time.process_time() - cpu,
                command=sys.orig_argv,
                **clock(),
            ),
        )
    print(job.count, ERR, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
