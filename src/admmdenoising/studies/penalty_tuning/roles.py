"""Only the two dev-selected centers can enter the E13 transfer plan."""

from itertools import product

from admmdenoising.studies.intermediate_training.data import check

from .design import CFG, GRID, SEEDS, TEST


def plan_roles(s, p):
    """Map scientific roles onto the distinct settings permitted at the two centers."""
    check(s in GRID and p in GRID, "Noncanonical or extra center")
    roles = dict(zip(CFG["test_roles"], ["O", "S@" + s, "P@" + s, "P@" + p], strict=True))
    # If both solvers select the same center, two scientific roles share one pooled prediction.
    # Schedule that computation once per seed.
    settings = list(dict.fromkeys(roles.values()))
    comparisons = []
    used = {}
    for name in CFG["comparisons"][TEST]:
        candidate, baseline = [roles[t] for t in name.split("-")]
        # The tuning increment is exactly zero by identity when both roles coincide.
        key = candidate, baseline
        first = used.setdefault(key, name) if candidate != baseline else None
        comparisons.append(dict(label=name, candidate=candidate, baseline=baseline, unique=first))
    jobs = [
        dict(
            arm=a,
            seed=i,
            step=1 if a == "O" else 8,
            conditioning="spatial",
            rho=None if a == "O" else a[2:],
        )
        for a, i in product(settings, SEEDS)
    ]
    return dict(
        scalar=s,
        pooled=p,
        roles=roles,
        settings=settings,
        comparisons=comparisons,
        jobs=jobs,
        expected=dict(
            predictions=360 * len(settings),
            scores=1080 * len(settings),
            pairs=360,
            with_E11=cache(settings, {"S@0.5", "P@0.5"}),
            without_E11=cache(settings, set()),
        ),
    )


def cache(settings, available):
    """Identify available half-penalty controls and the predictions still needed."""
    hits = [k for k in settings if k in {"S@0.5", "P@0.5"} and k in available]
    missing = [k for k in settings if k != "O" and k not in hits]
    return dict(
        E11=hits,
        compute=missing,
        new=360 * len(missing),
        reused=360 * (1 + len(hits)),
        logical_steps=2880 * len(missing),
        new_calls=2520 * len(missing),
    )


def independently_check(spec, s, p):
    """Reconstruct the exact allowlist without using the role generator or cache function."""
    check(s in GRID and p in GRID and (spec["scalar"], spec["pooled"]) == (s, p), "Center mismatch")
    a, b, c = "S@" + s, "P@" + s, "P@" + p
    settings = ["O", a, b] + ([c] if s != p else [])
    check(
        spec["roles"] == {"O": "O", "S(S)": a, "P(S)": b, "P(P)": c}
        and spec["settings"] == settings,
        "Extra test setting",
    )
    names = ["P(S)-S(S)", "P(P)-S(S)", "P(P)-P(S)", "S(S)-O", "P(S)-O", "P(P)-O"]
    aliases = names if s != p else [names[0], names[0], None, names[3], names[4], names[4]]
    pairs = [(b, a), (c, a), (c, b), (a, "O"), (b, "O"), (c, "O")]
    check(
        len(spec["comparisons"]) == 6
        and len(spec["jobs"]) == 3 * len(settings)
        and all(isinstance(r, dict) for r in spec["comparisons"] + spec["jobs"]),
        "Unexpected test roster",
    )
    check(
        [(r["label"], r["unique"], (r["candidate"], r["baseline"])) for r in spec["comparisons"]]
        == list(zip(names, aliases, pairs, strict=True)),
        "Unexpected transfer comparison",
    )
    jobs = [(j["arm"], j["rho"], j["step"], j["conditioning"], j["seed"]) for j in spec["jobs"]]
    wanted = [
        (k, None if k == "O" else k[2:], 1 if k == "O" else 8, "spatial", seed)
        for k in settings
        for seed in (62026, 62027, 62028)
    ]
    check(jobs == wanted, "Duplicate, missing or extra test job")
    exp = spec["expected"]
    check(
        [exp["predictions"], exp["scores"]] == ([1080, 3240] if s == p else [1440, 4320])
        and exp["pairs"] == 360,
        "Coverage",
    )
    new = (0 if p == "0.5" else 360) if s == "0.5" else (720 if s == p or p == "0.5" else 1080)
    for mode, n in (("with_E11", new), ("without_E11", 360 * (len(settings) - 1))):
        hits = [k for k in settings if mode == "with_E11" and k.endswith("@0.5")]
        check(
            exp[mode]
            == dict(
                E11=hits,
                compute=[k for k in settings[1:] if k not in hits],
                new=n,
                reused=exp["predictions"] - n,
                logical_steps=n * 8,
                new_calls=n * 7,
            ),
            mode,
        )
    return settings
