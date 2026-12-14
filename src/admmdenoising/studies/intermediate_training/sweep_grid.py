"""Balanced score cube, exclusive leave-out fitting and contrast roster for E09s."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from .data import check, read_json, read_rows, verify
from .stats import FIELDS as ORIGINAL
from .stats import TOTALS as ORIGINAL_TOTALS
from .stats import case_axis
from .sweep_design import CENTERS, OUT, PLAN, REFS, SEEDS, SOLVERS, TIE, choose, folds

GROUPS = {
    "RU": ("raw-only", "uniform"),
    "RS": ("raw-only", "spatial"),
    "MU": ("mixed", "uniform"),
    "MS": ("mixed", "spatial"),
}
CODES = dict(zip(SOLVERS + ["single", "fire-shuffled"], "SFPOH", strict=True))
CROSS = [("MU", "RU"), ("MS", "RS"), ("RS", "RU"), ("MS", "MU")]
SPPS = ("both", "8", "32")
FIELDS = ORIGINAL + (
    "luminance_rmse",
    "luminance_bias",
    "dim_n",
    "highlight_n",
    "total_s",
    "solver_s",
    "map_s",
    "denoiser_s",
    "pixels",
)
TOTALS = set(ORIGINAL_TOTALS) | {"dim_n", "highlight_n", "pixels"}
COST = FIELDS.index("total_s")
DATES = ["all"] + list(map(str, SEEDS))
BM = ["S-O", "F-S", "P-S", "F-O", "P-O", "F-P"]
DEN = {
    "persistent_pos": "raw_pos",
    "persistent_neg": "raw_neg",
    "new_pos": "eligible_new_pos",
    "new_neg": "eligible_new_neg",
    "lost_highlights": "eligible_highlights",
}
HIGH = {"psnr_db", "ssim"}
NEUTRAL = {"luminance_bias", "highlight_bias", "dim_bias"}


def code(g, m, c=None):
    """Encode a training group, solver and optional penalty as a lookup key."""
    return g + "/" + m + ("@" + format(c, "g") if c is not None else "")


def ident(row):
    """Reconstruct the method key from one exported score row."""
    group = next(g for g, v in GROUPS.items() if v == (row["distribution"], row["conditioning"]))
    solver = CODES[row["solver"]]
    return code(group, solver, float(row["rho"]) if row["rho"] else None)


def scale(n):
    """Convert frame means back to totals only for additive metrics."""
    return np.array([n if k in TOTALS else 1 for k in FIELDS])


def metrics(values):
    """Name the score vector entries and derive related report fields."""
    result = dict(zip(FIELDS, values, strict=True))
    for name, den in DEN.items():
        result[name + "_rate"] = result[name] / result[den] if result[den] else None
    return result


@dataclass(frozen=True)
class Contrast:
    """Describe the operands and selection rule behind one comparison."""

    policy: str
    group: str
    effect: str
    # Operands in baseline, candidate order. Repeat for group B in an interaction.
    terms: tuple
    kind: str

    @property
    def name(self):
        """Build a stable label from policy, group and effect."""
        return f"{self.policy}/{self.group}/{self.effect}"

    @property
    def interaction(self):
        """Identify a difference of two paired effects by its four operands."""
        return len(self.terms) == 4

    @property
    def held(self):
        """Identify a policy that omits the scored scene during selection."""
        return self.policy.startswith("held-")

    @property
    def fitted(self):
        """Report whether the penalty depends on development scores."""
        return self.policy in ("matched", "optimized", "held-matched", "held-optimized")

    @property
    def info(self):
        """Export comparison identifiers alongside each derived measurement."""
        return dict(
            contrast=self.name,
            policy=self.policy,
            group=self.group,
            effect=self.effect,
            kind=self.kind,
        )


def roster(centers, shuffle):
    """Enumerate solver, training and optional placement contrasts for available centers."""
    items = []
    for policy in [
        "historical",
        *("fixed-" + str(c) for c in centers),
        "matched",
        "optimized",
        "held-matched",
        "held-optimized",
    ]:
        historical = policy == "historical"
        comparisons = ["S-O", "F-S", "F-O"] if historical else BM
        for g, pair in product(GROUPS, comparisons):
            a, b = pair.split("-")
            items.append(Contrast(policy, g, pair, ((g, b), (g, a)), "solver"))
        # A comparison of two training groups at different scalar-selected centers would
        # confound a matched interaction. Use the fixed grid or label separate optima.
        if policy in ("matched", "held-matched"):
            continue
        for g, h in CROSS:
            kind = "training" if g[0] != h[0] else "conditioning"
            for mode in "OSF" if historical else "SFP":
                items.append(Contrast(policy, g + "-" + h, mode, ((h, mode), (g, mode)), kind))
            for pair in comparisons:
                if pair == "F-P":
                    continue
                a, b = pair.split("-")
                items.append(
                    Contrast(
                        policy,
                        g + "-" + h,
                        pair,
                        ((h, b), (h, a), (g, b), (g, a)),
                        kind + "-interaction",
                    )
                )
    for pol, g in product(("matched", "optimized"), GROUPS):
        for m in ("S", "F"):
            items.append(
                Contrast(pol, g, m + "-historical", ((g, "old" + m), (g, m)), "unit-sensitivity")
            )
    if shuffle:
        for pair in ("F-S", "H-S", "F-H"):
            a, b = pair.split("-")
            items.append(Contrast("shuffle", "MS", pair, (("MS", b), ("MS", a)), "placement"))
    check(len(set(c.name for c in items)) == len(items), "Contrast collision")
    return items


class Grid:
    """Align development scores by method, fit, reference and observation."""

    def __init__(self, centers, shuffle=False):
        """Validate block coverage and prepare error and cost arrays for selection."""
        self.dev, self.parents = case_axis(read_json(OUT / "run.json")["entries"], "both")
        self.centers = sorted(centers)
        self.shuffle = shuffle
        self.families = [e["family"] for e in self.dev[::6]]
        self.roster = roster(self.centers, shuffle)
        self.cases = {e["case"]: i for i, e in enumerate(self.dev)}
        self.data = {}
        seen = set()
        sh = PLAN["shuffle_seeds"]
        self.shuffle_rho = read_json(OUT / "shuffle-decision.json")["rho"] if shuffle else None
        self.shuffles = np.full((5, 3, 3, 10, 2, 3, len(FIELDS)), np.nan)
        for name in ["controls", *map(str, self.centers), *(["shuffle"] if shuffle else [])]:
            if name == "controls":
                p = OUT / "controls.csv.gz"
            else:
                p = OUT / name / "per-case.csv.gz"
                verify(p, read_json(p.parent / "checks.json")["tables"][p.name])
            for r in read_rows(p):
                key = ident(r)
                j = self.cases[r["case"]]
                check(
                    all(str(v) == r[k] for k, v in self.dev[j].items()) and r["status"] == "ok",
                    r["case"],
                )
                sid = None if name != "shuffle" else sh.index(int(r["shuffle_seed"]))
                ix = (
                    REFS.index(r["reference"]),
                    SEEDS.index(int(r["training_seed"])),
                    j // 6,
                    (j % 6) // 3,
                    j % 3,
                )
                check((key, sid, ix) not in seen, (key, sid, ix))
                seen.add((key, sid, ix))
                if sid is not None:
                    check(key == code("MS", "H", self.shuffle_rho), key)
                    dest = self.shuffles[sid]
                else:
                    if key not in self.data:
                        self.data[key] = np.full((3, 3, 10, 2, 3, len(FIELDS)), np.nan)
                    dest = self.data[key]
                dest[ix] = [float(r[k]) for k in FIELDS]
        if shuffle:
            check(np.isfinite(self.shuffles).all(), "Missing shuffle")
            self.data[code("MS", "H", self.shuffle_rho)] = self.shuffles.mean(0)
        check(
            len(self.data) == 12 + 12 * len(self.centers) + int(shuffle)
            and all(np.isfinite(x).all() for x in self.data.values()),
            "Incomplete score cube",
        )
        den = [
            FIELDS.index(k)
            for k in (*DEN.values(), "raw_rgb_rmse", "dim_n", "highlight_n", "pixels")
        ]
        ref = self.data["RU/O"][:, 0:1, ..., den]
        for k, arr in self.data.items():
            check(
                np.allclose(arr[..., den], ref, atol=1e-10, rtol=0), ("Inconsistent denominator", k)
            )
        self.inputs = {}
        if not self.centers:
            self.roster = [c for c in self.roster if c.policy == "historical"]
            return
        for g, m in product(GROUPS, "SFP"):
            # Construct per-parent vectors independently before any exclusion.
            x = np.stack([self.data[code(g, m, c)][0] for c in self.centers]).mean(4).mean(3)
            self.inputs[g, m] = x[..., 0], x[..., COST]

    def fit(self, exclude="all", seeds=None, parents=None):
        """Choose penalties on all allowed scenes and again with each scene withheld."""
        seeds = list(range(3)) if seeds is None else seeds
        parents = list(range(10)) if parents is None else parents
        choices, records = {}, []
        # The sentinel -1 uses the full allowed set. Every other key identifies a scene that must
        # be absent from both error and timing averages.
        for held, subset in [(-1, parents), *folds(parents)]:
            check(held not in subset and len(subset) == len(parents) - int(held != -1), "Leakage")
            for (g, m), (q, t) in self.inputs.items():
                rho = choose(q, t, self.centers, subset, seeds)
                choices[g, m, held] = rho
                values = q[:, seeds, :][:, :, subset].mean(1).mean(1)
                costs = t[:, seeds, :][:, :, subset].mean(1).mean(1)
                for c, v, cost in zip(self.centers, values, costs, strict=True):
                    records.append(
                        dict(
                            excluded=exclude,
                            held=self.parents[held] if held >= 0 else "none",
                            group=g,
                            solver=m,
                            training_parents="|".join(self.parents[i] for i in subset),
                            training_seeds="|".join(str(SEEDS[i]) for i in seeds),
                            rho=c,
                            q=v,
                            cost_s=cost,
                            tie_set=bool(v <= values.min() + TIE),
                            selected=c == rho,
                            boundary=c in (min(self.centers), max(self.centers)),
                        )
                    )
        return choices, records

    def schedule(self, contrast, choices, parents):
        """Resolve the comparison's operands to a method key for every scene."""

        def setting(g, m, p):
            """Translate a fixed or fitted operand into the correct per-scene lookup key."""
            pol = contrast.policy
            if m == "O":
                return code(g, m)
            if m.startswith("old") or pol == "historical":
                return code(g, m[-1], 1)
            if pol == "shuffle":
                return code(g, m, self.shuffle_rho)
            if pol.startswith("fixed-"):
                return code(g, m, float(pol[6:]))
            mode = "S" if pol.endswith("matched") else m
            return code(g, m, choices[g, mode, p if contrast.held else -1])

        return tuple(tuple(setting(g, m, p) for p in parents) for g, m in contrast.terms)

    def resolve(self, schedule, parents):
        # operand, reference, training seed, parent, spp, repeat, field
        """Gather the scheduled score arrays in matching scene order."""
        return np.stack(
            [
                np.stack([self.data[k][:, :, p] for k, p in zip(arm, parents, strict=True)], axis=2)
                for arm in schedule
            ]
        )


def selection_summary(grid, choices):
    """Report how often each center wins across the leave-one-scene-out folds."""
    for g, m in product(GROUPS, "SFP"):
        chosen = choices[g, m, -1]
        vals = [choices[g, m, i] for i in range(10)]
        freq = Counter(vals)
        yield dict(
            group=g,
            solver=m,
            rho=chosen,
            boundary=chosen in (min(grid.centers), max(grid.centers)),
            folds_agree=freq[chosen],
            fold_min=min(vals),
            fold_max=max(vals),
            fold_sd=np.std(vals, ddof=1),
            **{"folds_" + str(c): freq[c] for c in grid.centers},
        )
