"""The same physical keys back the three claims, guide experiment and secondary pipelines."""

from admmdenoising.studies.pooled_variance.design import config

from .plan import CFG, FULL, OIDNS, PREV, methods, read_json, single


def design(selection):
    """Map scientific comparisons to unique execution jobs and named aliases."""
    registry = {}
    aliases = {}
    contrasts = {}
    old = read_json(PREV / "method-registry.json")
    original = {x["method"]: x for x in old["methods"]}

    def add(name, m):
        """Allow aliases to share a prediction only when their full settings agree."""
        key = m["method"]
        assert registry.setdefault(key, m) == m
        assert aliases.setdefault(name, key) == key
        return key

    def pair(tag, kind, m, a, b, k=0, rho=None, interaction=None):
        """Register a matched contrast and its optional interaction after resolving aliases."""

        def key(x):
            """Translate a display name into its physical prediction key."""
            return aliases.get(x, x)

        # A shuffle control can name several predictions. Keep the full list so analysis can
        # average their scores without averaging the pixels.
        candidates = [key(j) for j in a] if isinstance(a, list) else [key(a)]
        controls = [key(j) for j in b] if isinstance(b, list) else [key(b)]
        assert tag not in contrasts and all(v in registry for v in candidates + controls), tag
        contrasts[tag] = dict(
            kind=kind,
            model=m,
            k=k,
            rho=rho,
            candidate=candidates,
            baseline=controls,
            interaction=interaction,
            primary=kind == "matched"
            and tag.endswith("/weighting")
            and k == 8
            and m in CFG["representatives"].values(),
        )

    # Preserve the E05 historical, E02, both fixed and both tuned pooled centers, and cap controls.
    for name, value in old["aliases"].items():
        if (
            name.startswith(("historical/", "e02/", "pool/"))
            or name in ("raw", "oidn/direct", "1k-spatial/direct")
            or name.endswith(("/cap", "/cap-only"))
        ):
            add(name, original[value])
    for label, (a, b) in old["pairs"].items():
        if (
            label.startswith(("historical/", "e02/", "pool/"))
            and a in registry
            and all(v in registry for v in (b if isinstance(b, list) else [b]))
        ):
            m = original[a]
            pair(label, "previous", m["model"], a, b, m["step"], m["rho"])
    add("alone/gmon", config("none", "gmon", 0))
    add("oidn/gmon", config("oidn", "gmon", 1))
    for a, b in [
        ("alone/gmon", "raw"),
        ("alone/cap", "raw"),
        ("oidn/gmon", "oidn/direct"),
        ("oidn/cap", "oidn/direct"),
        ("1k-spatial/cap", "1k-spatial/direct"),
        ("oidn/cap-only", "raw"),
        ("1k-spatial/cap-only", "raw"),
        ("oidn/gmon", "oidn/cap"),
        ("alone/gmon", "alone/cap"),
    ]:
        pair("preprocess/" + a + "-vs-" + b, "robust", registry[aliases[a]]["model"], a, b)

    for m, sel in selection.items():
        s = sel["direct"]["sigma_255"]
        once = add(m + "/single", single(m, s))
        assert once == sel["direct"]["method"]
        pair(f"direct/{m}/raw", "standalone", m, once, "raw", 1)
        pair(f"direct/{m}/guided", "standalone", m, once, "oidn/direct", 1)
        for k in CFG["grid_k"] + ([3, 12] if m in OIDNS else []):
            fixed = k in (3, 12)
            r = 0.5 if fixed else sel["per_k"][str(k)]["scalar"]["rho"]
            mode = "fixed" if fixed else "matched"
            tag = f"{mode}/{m}/k{k}"
            ids = {}
            for job in methods(m, s, [k], [r]):
                key = job["solver"]
                if key == "pool-shuffled":
                    key += "-" + str(job["permutation"])
                ids[key] = add(tag + "/" + key, job)
            assert len(ids) == 10
            shuffled = [ids["pool-shuffled-" + str(seed)] for seed in CFG["shuffles"]]
            a, b, c, d = (ids[x] for x in ("scalar", "firefly", "pooled", "flat"))
            for label, lhs, rhs in [
                ("iteration", a, once),
                ("weighting", c, a),
                ("net", c, once),
                ("guided-once", c, "oidn/direct"),
                ("pooled-firefly", c, b),
                ("pooled-shuffle", c, shuffled),
                ("pooled-flat", c, d),
                ("firefly-scalar", b, a),
                ("firefly-shuffle", b, ids["fire-shuffled"]),
                ("firefly-direct", b, once),
                ("flat-scalar", d, a),
                ("flat-direct", d, once),
            ]:
                pair(tag + "/" + label, mode, m, lhs, rhs, k, r)

        def pipeline(trio, part, k):
            """Register the selected pipeline variants at one iteration budget."""
            keys = {}
            for w, x in trio.items():
                job = methods(m, s, [x["step"]], [x["rho"]], [(w, None)])[0]
                assert job["method"] == x["method"]
                keys[w] = add(part + "/" + w, job)
            for w in CFG["grid_weights"]:
                pair(part + "/" + w + "-direct", "optimized", m, keys[w], once, k, trio[w]["rho"])
            for a, b in (("pooled", "scalar"), ("firefly", "scalar"), ("pooled", "firefly")):
                pair(part + "/" + a + "-" + b, "optimized", m, keys[a], keys[b], k, trio[a]["rho"])
            pair(
                part + "/pooled-guided",
                "optimized",
                m,
                keys["pooled"],
                "oidn/direct",
                k,
                trio["pooled"]["rho"],
            )

        for k, trio in sel["per_k"].items():
            pipeline(trio, f"optimized/{m}/k{k}", int(k))
        pipeline(sel["best"], f"optimized/{m}/best", 0)
    if set(OIDNS) <= set(selection):
        pair("guides/direct", "guides", "oidn", "oidn/single", "oidn-rgb/single", 1)
        for k in (2, 3, 4, 8, 12):
            rho = 0.5 if k in (3, 12) else selection["oidn"]["per_k"][str(k)]["scalar"]["rho"]
            tag = f"guides/k{k}"
            ids = {}
            for m in OIDNS:
                for job in methods(
                    m, None, [k], [rho], [(w, None) for w in ("scalar", "pooled", "flat")]
                ):
                    ids[m, job["solver"]] = add(tag + "/" + m + "/" + job["solver"], job)
                for a, b in (("pooled", "flat"), ("flat", "scalar"), ("pooled", "scalar")):
                    pair(
                        tag + "/" + m + "/" + a + "-" + b, "guides", m, ids[m, a], ids[m, b], k, rho
                    )
                pair(
                    tag + "/" + m + "/flat-direct",
                    "guides",
                    m,
                    ids[m, "flat"],
                    m + "/single",
                    k,
                    rho,
                )
            for w in ("scalar", "pooled", "flat"):
                pair(
                    tag + "/guided-rgb-" + w,
                    "guides",
                    "oidn",
                    ids["oidn", w],
                    ids["oidn-rgb", w],
                    k,
                    rho,
                )
            pair(
                tag + "/interaction",
                "guides",
                "oidn",
                ids["oidn", "pooled"],
                ids["oidn-rgb", "pooled"],
                k,
                rho,
                [ids["oidn", "flat"], ids["oidn-rgb", "flat"]],
            )
    return dict(
        methods=sorted(registry.values(), key=lambda x: x["method"]),
        aliases=aliases,
        pairs=contrasts,
    )


def subset(selection, m):
    """Restrict the selection to a model and any required guide controls."""
    if m == "oidn-rgb":
        assert "oidn" in selection
    reg = design(selection)
    return [x for x in reg["methods"] if x["model"] == m]
