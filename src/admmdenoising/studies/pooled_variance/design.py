"""E05 transfer registry. Reuse E02's complete search and its selection rules."""

from dataclasses import asdict
from pathlib import Path

from admmdenoising.studies.iteration_count.run import CONDITIONING, Trajectory, grid_jobs
from admmdenoising.studies.iteration_count.select import (
    boundary_jobs,
    descriptor,
    pick_by_k,
    strength_jobs,
    winner,
)

from .data import CONFIG, read_json

E2 = Path("results/records/iteration_count")
E3 = Path("results/records/sample_statistics")
AXES = read_json(Path("configs/protocols/iteration_count.json"))
CFG = read_json(CONFIG)
RULES = {"config": {"paired_tie_atol": CFG["tie"]}, "e02_config": AXES}


def config(model, solver, k, rho=None, sigma=15, alpha=None, seed=None, mode=None):
    """Normalize model, solver and conditioning options into a physical method record."""
    if model == "oidn":
        sigma = None
    if solver == "scalar":
        alpha = 0.0
    elif rho is not None and alpha is None:
        alpha = 0.9
    if model == "none":
        sigma = None
        mode = "none"
    job = Trajectory(model, sigma, solver, rho, alpha)
    default = CONDITIONING.get(model, "none")
    mode = mode or default
    key = job.key + ("-c" + mode if mode != default else "") + (f"-p{seed}" if seed else "")
    return dict(
        **asdict(job),
        conditioning=mode,
        permutation=seed,
        trajectory_id=key,
        step=k,
        method=f"{key}-k{k}",
    )


def from_job(j, k):
    """Convert a trajectory prefix to the corresponding transfer configuration."""
    return config(j["model"], j["solver"], k, j["rho"], j["sigma_255"], j["alpha"])


def expand(jobs):
    """Flatten each scheduled trajectory into its requested step counts."""
    return [from_job(j["trajectory"], k) for j in jobs for k in j["steps"]]


def grid():
    """Reuse the iteration study's full development grid."""
    return expand(grid_jobs(AXES))


def boundaries(rows):
    """Identify grid extensions triggered by a boundary winner."""
    jobs, why = boundary_jobs(RULES, rows)
    return expand(jobs.registry()), why


def select(rows):
    """Choose settings at each budget and schedule spatial-strength comparisons."""
    choices = pick_by_k(RULES, rows)
    return choices, expand(strength_jobs(RULES, choices).registry())


def transfer(choices=None, strengths=None):
    # Every alias references the same physical configuration. Only one prediction
    # is counted for each distinct method at each observation.
    """Build the transfer registry with aliases for shared predictions and paired controls."""
    methods, aliases, pairs = {}, {}, {}

    def add(name, *args):
        """Register a physical method once and attach its scientific label."""
        obj = args[0] if isinstance(args[0], dict) else config(*args)
        key = obj["method"]
        assert key not in methods or methods[key] == obj
        assert name not in aliases or aliases[name] == key
        aliases[name] = key
        methods[key] = obj
        return key

    def pair(label, a, b):
        """Link a candidate to one baseline or a list of matched shuffle controls."""
        assert label not in pairs
        pairs[label] = [aliases.get(a, a), b if isinstance(b, list) else aliases.get(b, b)]

    def pick(name, item):
        """Resolve a selected trajectory and step to an execution method."""
        return add(name, from_job(item["trajectory"], item["step"]))

    def center(tag, model, k, rho, sigma, *, shuffle=False):
        """Construct matched controls at one model, budget and mean penalty."""
        a = add(tag + "/scalar", model, "scalar", k, rho, sigma)
        b = add(tag + "/firefly", model, "firefly", k, rho, sigma)
        direct = add(tag + "/direct", model, "single", 1, None, sigma)
        pair(tag + "/penalty", b, a)
        pair(tag + "/scalar-direct", a, direct)
        pair(tag + "/firefly-direct", b, direct)
        if shuffle:
            shuffled = add(tag + "/shuffled", model, "fire-shuffled", k, rho, sigma, 0.9, 12026)
            pair(tag + "/placement", b, shuffled)

    def pooled(label, k, rho):
        """Add the pooled method and its neighborhood and histogram controls."""
        tag = f"pool/{label}/k{k}"
        center(tag, "1k-spatial", k, rho, 15, shuffle=True)
        native = add(tag + "/pooled", "1k-spatial", "pooled", k, rho)
        # Flat pooling removes surface guidance. Histogram matching keeps the dominance weights but
        # places them in pooled-variance order.
        for variant in ("flat", "histogram"):
            add(
                tag + "/" + variant,
                "1k-spatial",
                variant,
                k,
                rho,
                15,
                0.9,
                12026 if variant == "histogram" else None,
            )
        shuffles = [
            add(f"{tag}/s{seed}", "1k-spatial", "pool-shuffled", k, rho, 15, 0.9, seed)
            for seed in CFG["shuffles"]
        ]
        for base in ("scalar", "firefly", "histogram", "flat", "direct"):
            pair(tag + "/pooled-" + base, native, tag + "/" + base)
        pair(tag + "/histogram-firefly", tag + "/histogram", tag + "/firefly")
        pair(tag + "/pooled-shuffle", native, shuffles)
        for base in ("oidn", "1k-spatial"):
            pair(tag + "/pooled-" + base, native, base + "/direct")
            pair(tag + "/pooled-cap-" + base, native, base + "/cap")

    add("raw", "none", "raw", 0)
    for model in CFG["models"]:
        k, r, s = CFG["historical"][model]
        base = add(model + "/direct", model, "single", 1, None, s)
        center("historical/" + model, model, k, r, s, shuffle=True)
        a = add(model + "/repeat", model, "repeat", k, None, s)
        b = add(model + "/blend", model, "blend", 1, r, s)
        pair(model + "/repeat-direct", a, base)
        pair(model + "/blend-direct", b, base)
        if model.startswith("1k-"):
            mode = "uniform" if model == "1k-spatial" else "spatial"
            for solver in ("single", "scalar", "firefly"):
                v = add(
                    model + "/cross-" + solver,
                    model,
                    solver,
                    1 if solver == "single" else 8,
                    None if solver == "single" else 1,
                    15,
                    None,
                    None,
                    mode,
                )
                pair(
                    model + "/crossed-" + solver,
                    v,
                    base if solver == "single" else "historical/" + model + "/" + solver,
                )
        if model in CFG["caps"]:
            width, mult = CFG["caps"][model]
            solver = f"cap{width}x{mult}"
            cap = add(model + "/cap", model, solver, 1)
            add(model + "/cap-only", "none", solver, 0)
            pair(model + "/cap-direct", cap, base)
    add("alone/cap", "none", "cap5x2", 0)
    pair("alone/cap-raw", "alone/cap", "raw")
    pair("spatial-uniform/direct", "1k-spatial/direct", "1k-uniform/direct")
    pair("spatial-oidn/direct", "1k-spatial/direct", "oidn/direct")

    historical = read_json(E2 / "selection.json")["choices"]
    controls = read_json(Path("configs/protocols/sample_estimators.json"))["settings"]
    estimators = read_json(E3 / "estimators/selection.json")["settings"]
    for tag, (m, k, r, s) in controls.items():
        a = "e03/" + tag
        center(a, m, k, r, s)
        sel = estimators[tag]["winner"]
        if sel in ("pooled-relative", "firefly-times-disagreement"):
            add(a + "/winner", m, "pooled" if sel == "pooled-relative" else "product", k, r, s)
            pair(a + "/winner-scalar", a + "/winner", a + "/scalar")
            pair(a + "/winner-firefly", a + "/winner", a + "/firefly")
        else:
            assert sel in ("scalar", "firefly")
    for model in CFG["models"]:
        old = historical[model + "/main"]
        tag = "e02/" + model
        for choice in (
            "one_pass",
            "short_including_one_pass",
            "best_iterative",
            "best_weaker_strength",
        ):
            pick(tag + "/" + choice, old[choice])
        for label in ("short_including_one_pass", "best_iterative", "best_weaker_strength"):
            pair(tag + "/" + label + "-direct", tag + "/" + label, tag + "/one_pass")
        q = old["short_including_one_pass"]
        short = q["trajectory"]
        center(tag + "/short", model, q["step"], short["rho"], short["sigma_255"])
        for model2 in ("oidn", "1k-spatial"):
            if model == model2:
                pair(tag + "/short-cap", tag + "/short_including_one_pass", model + "/cap")
                for j in (q["step"], 8):
                    add(f"{tag}/repeat{j}", model, "repeat", j)
                    tr = old["per_k"][str(j)]["scalar"]["trajectory"]
                    add(f"{tag}/blend{j}", model, "blend", 1, tr["rho"])
    for k, r in CFG["pooled_fixed"]:
        pooled("fixed", k, r)
    if choices is not None:
        for m in CFG["models"]:
            lane = choices[m + "/main"]
            tag = "retuned/" + m
            base = pick(tag + "/direct", lane["one_pass"])
            for name in ("best_iterative", "best_including_one_pass", "short_including_one_pass"):
                p = pick(tag + "/" + name, lane[name])
                pair(tag + "/" + name + "-direct", p, base)
            weaker = [
                r
                for r in strengths
                if r["model"] == m and (m in ("frozen", "oidn") or r["sigma_255"] == 15)
            ]
            weak = descriptor(winner(weaker, CFG["tie"]))
            lane["best_weaker_strength"] = weak
            pick(tag + "/weak", weak)
            pair(tag + "/weak-direct", tag + "/weak", base)
            short = lane["loops"]["scalar"]["short"]["step"]
            for st, trio in lane["per_k"].items():
                k = int(st)
                a = tag + f"/k{k}"
                tr = trio["scalar"]["trajectory"]
                center(a, m, k, tr["rho"], tr["sigma_255"], shuffle=k in (short, 8))
                other = pick(a + "/independent", trio["independent_firefly"])
                pair(a + "/independent-scalar", other, a + "/scalar")
                if k in (short, 8):
                    repeated = add(a + "/repeat", m, "repeat", k, None, tr["sigma_255"])
                    blend = add(a + "/blend", m, "blend", 1, tr["rho"], tr["sigma_255"])
                    pair(a + "/firefly-repeat", a + "/firefly", repeated)
                    pair(a + "/firefly-blend", a + "/firefly", blend)
                if m == "1k-spatial" and k in (2, 8):
                    assert tr["sigma_255"] == 15
                    pooled("retuned", k, tr["rho"])
            for solver in ("scalar", "firefly"):
                for label in ("short", "best"):
                    p = pick(tag + "/" + solver + "-" + label, lane["loops"][solver][label])
                    pair(tag + "/" + solver + "-" + label + "-direct", p, base)
    for a, b in pairs.values():
        assert a in methods and all(x in methods for x in (b if isinstance(b, list) else [b]))
    return dict(methods=list(methods.values()), aliases=aliases, pairs=pairs)
