"""Logical cell definitions and conditioning for E03."""

import numpy as np

from admmdenoising.core.weights import penalty_map, shuffle_map
from admmdenoising.models.ffdnet import spatial_sigma


def strength_name(w, c):
    """Encode the solver and conditioning strengths separately in the grid label."""
    return f"w{w:g}-c{c:g}"


def condition_name(c):
    """Name a uniform, default positive or custom conditioning strength."""
    return "uniform" if not c else "positive" if c == 0.9 else f"c{c:g}"


def design(plan, split, chosen=None):
    """Each row is section, setting, control, conditioning, penalty, steps and map target."""
    cfg, est = plan["config"], plan["estimators"]
    for sid, (model, k, rho, sigma) in est["settings"].items():
        c = {"1k-spatial": "positive", "oidn": "guides"}.get(model, "uniform")
        base = [*est["native"], "relative-variance", "split-advantage"]
        base.extend(f"shuffle-{s}" for s in est["shuffle_seeds"])
        base.extend(f"rank-{name}" for name in est["matched"])
        for p in est["sparse_percent"]:
            base.extend(
                f"{kind}-{p}"
                for kind in (
                    "sparse-centered",
                    "sparse-one-sided",
                    "sparse-mean",
                    "shuffle-sparse-centered",
                    "shuffle-sparse-one-sided",
                )
            )
        assert len(base) == len(set(base)) == 41
        yield "estimators", sid, "direct", c, "direct", 1, ""
        for w in base:
            yield "estimators", sid, w, c, w, k, ""
        for w in ("scalar", "firefly"):
            yield "estimators", sid, f"{w}-plus2", c, w, k + 2, ""
        if model.startswith("1k"):
            for b in cfg["strengths"]:
                cc = condition_name(b)
                yield "strength", sid, f"direct-c{b:g}", cc, "direct", 1, ""
                for a in cfg["strengths"]:
                    key = strength_name(a, b)
                    if split == "legacy" and a not in (0, 0.9):
                        if chosen[sid]["winner"] not in (key,) and not (
                            b == 0 and chosen[sid]["alpha_w"] == a
                        ):
                            continue
                    w = "scalar" if not a else "firefly" if a == 0.9 else f"w{a:g}"
                    yield "strength", sid, key, cc, w, k, ""
        if model != "oidn" and not sid.endswith("-alt"):
            for cc in cfg["conditioning"]:
                for w in ("direct", "scalar", "firefly"):
                    yield "conditioning", sid, f"{cc}_{w}", cc, w, 1 if w == "direct" else k, ""
                if cc.startswith("positive"):
                    for s in cfg["conditioning_shuffle_seeds"]:
                        scram = f"{cc}-shuffle-{s}"
                        for w in ("direct", "scalar", "firefly"):
                            yield (
                                "conditioning",
                                sid,
                                f"{scram}_{w}",
                                scram,
                                w,
                                1 if w == "direct" else k,
                                "",
                            )
                        yield "conditioning", sid, f"{cc}_shuffle-{s}", cc, f"shuffle-{s}", k, ""
        if split == "legacy":
            for source, target in cfg["oracle"]["construct_score"]:
                assert source != target
                for w in (
                    "direct",
                    "scalar",
                    "firefly",
                    "variance",
                    "pooled-relative",
                    "variance-firefly",
                    *(f"shuffle-{s}" for s in cfg["oracle"]["seeds"]),
                ):
                    yield "oracle", sid, w, c, w, 1 if w == "direct" else k, source
                for name in ("raw-error", "advantage"):
                    for w in (
                        name,
                        f"rank-{name}",
                        f"reverse-{name}",
                        f"reverse-native-{name}",
                        *(f"{name}-shuffle-{s}" for s in cfg["oracle"]["seeds"]),
                    ):
                        yield "oracle", sid, w, c, w, k, source


def condition(fire, name, sigma):
    """Build the denoiser noise input and report its scale and clipping statistics."""
    if name == "guides":
        return None, {}
    base = sigma / 255
    if name == "uniform":
        c = np.full(fire.shape, base, np.float32)
    else:
        strength = float(name[1:]) if name.startswith("c") else 0.9
        h = penalty_map(fire, 1.0, strength)
        if name.startswith("inverse") or "equal" in name:
            value = base * h.astype(float) ** (-0.5 if name.startswith("inverse") else 0.5)
            if "equal" in name:
                value *= base / value.mean()
            c = np.clip(value, 0, 75 / 255).astype(np.float32)
        else:
            c = spatial_sigma(h, 1.0, base)
        if "shuffle" in name:
            permuted = shuffle_map(c, int(name.split("-")[-1]))
            assert np.array_equal(np.sort(permuted, axis=None), np.sort(c, axis=None))
            c = permuted
    # FFDNet packs each two-by-two RGB block into channels. Record the effective noise level at
    # that coarser resolution as well.
    packed = c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean((1, 3))
    stats = dict(
        full_mean=float(c.mean(dtype=float)),
        full_cap=float((c >= 75 / 255).mean()),
        packed_mean=float(packed.mean(dtype=float)),
        packed_min=float(packed.min()),
        packed_max=float(packed.max()),
        packed_cap=float((packed >= 75 / 255).mean()),
    )
    return (base if name == "uniform" else c), stats
