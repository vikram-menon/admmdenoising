"""Pilot coverage evidence. No predictions, method settings or evaluation results."""

import csv
import json
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import LUMA

from .data import REPORT, ROOT, canonical, read_inputs, read_json, sha256, write_json
from .metrics import save_csv
from .pilot import display, page, release_check


def project(rec, point):
    """Project a world-space feature into the planned camera's pixel coordinates."""
    eye, aim, fov = rec["camera"]
    f = np.subtract(aim, eye)
    f /= np.linalg.norm(f)
    left = np.cross([0, 1, 0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    v = np.subtract(point, eye)
    return tuple(
        np.rint(
            128 - 0.5 - 128 * np.array([left @ v, up @ v]) / (f @ v * np.tan(fov * np.pi / 360))
        ).astype(int)
    )


def coordinates(x, y):
    """Clamp a 64-pixel crop around the feature to the 256-pixel frame."""
    return int(np.clip(x - 32, 0, 192)), int(np.clip(y - 32, 0, 192))


def make():
    """Collect pilot coverage and visual examples from inputs and references alone."""
    release_check()
    plan = read_json(REPORT / "split-seeds.json")
    db = {v["id"]: v for v in read_json(ROOT / "dataset.json")["layouts"] if v["split"] == "dev-v2"}
    out = REPORT / ("pilot" if len(db) == 10 else f"pilot-{len(db)}")
    with (out / "raw-coverage.csv").open() as f:
        raw = [r for r in csv.DictReader(f) if r["reference"] == "mean"]
    with (out / "sample-examples.csv").open() as f:
        examples = [r for r in csv.DictReader(f) if r["reference"] == "mean"]
    with (out / "hdr-saturation.csv").open() as f:
        hdr = [r for r in csv.DictReader(f) if r["reference"] == "mean"]
    rows = []
    for rec in plan["parents"]:
        if rec["split"] != "dev-v2":
            continue
        pid, fam = rec["id"], rec["family"]
        base = dict(parent=pid, family=fam)
        if pid not in db:
            rows.append(
                dict(
                    **base,
                    feature="pending",
                    status="unavailable",
                    x=None,
                    y=None,
                    x0=None,
                    y0=None,
                    size=None,
                    spp=None,
                    repeat=None,
                    images=0,
                    positive_images=None,
                    negative_dim_images=None,
                    missing_images=None,
                    correct_dark_images=None,
                    evidence="No verified local export",
                    panel=None,
                )
            )
            continue
        cases = [r for r in raw if r["parent"] == pid]
        assert len(cases) == 6

        def count(k):
            """Sum the number of qualifying pixels across pilot observations."""
            return sum(int(r[k]) for r in cases)

        def support(k):
            """Count observations that contain at least one qualifying pixel."""
            return sum(int(r[k]) > 0 for r in cases)

        data, refs = read_inputs(rec, 8, 1, db[pid])
        data32, _ = read_inputs(rec, 32, 1, db[pid])
        t = refs["mean"] @ LUMA
        views = []

        def sample(feature, xy, description, status="present", spp=8, repeat=1):
            """Record the example's location, input budget and evidence for the named feature."""
            x, y = map(int, xy)
            x0, y0 = coordinates(x, y)
            assert 0 <= x < 256 and 0 <= y < 256
            left, top = slice(x0, x0 + 64), slice(y0, y0 + 64)
            sl = np.s_[top, left]
            a, b = (read_inputs(rec, n, repeat, db[pid])[0] for n in (8, 32))
            images = [
                ("8 spp", display(a["beauty"][sl])),
                ("32 spp", display(b["beauty"][sl])),
                ("Reference A", display(refs["A"][sl])),
                ("Reference B", display(refs["B"][sl])),
                ("8 spp albedo", display(a["albedo"][sl])),
                ("32 spp albedo", display(b["albedo"][sl])),
            ]
            views.append(
                (f"{pid}   /   {feature}   /   ({x0}, {y0}) + 64 px   /   repeat {repeat}", images)
            )
            rows.append(
                dict(
                    **base,
                    feature=feature,
                    status=status,
                    x=x,
                    y=y,
                    x0=x0,
                    y0=y0,
                    size=64,
                    spp=spp,
                    repeat=repeat,
                    images=6,
                    positive_images=support("raw_positive"),
                    negative_dim_images=support("dim_negative"),
                    missing_images=support("zero_miss_n"),
                    correct_dark_images=support("correct_dark"),
                    evidence=description,
                    panel=pid + "-crops.png",
                )
            )

        if fam == "diffuse":
            depth = data32["depth"]
            y, x = np.unravel_index(
                np.argmax(abs(np.diff(depth[45:190, 40:218], axis=1))), (145, 177)
            )
            sample(
                "Occlusion boundary",
                (x + 40, y + 45),
                "Maximum horizontal depth jump inside central window",
            )
            sample("Smooth receiver", (123, 227), "Continuous foreground diffuse floor")
        if fam in ("glossy", "emitter"):
            for kind in ("positive", "genuine highlight"):
                rows_for = [r for r in examples if r["parent"] == pid and r["event"] == kind]
                if rows_for:
                    r = max(
                        rows_for,
                        key=lambda e: (
                            float(e["raw_Y"]) - float(e["target_Y"])
                            if kind == "positive"
                            else float(e["target_Y"])
                        ),
                    )
                    sample(
                        kind,
                        (r["x"], r["y"]),
                        f"Raw positive events {count('raw_positive')}, top percentile pixels {count('highlight_n')}. Sample luminances {r['sample_Y']}",
                        spp=int(r["spp"]),
                        repeat=int(r["repeat"]),
                    )
                else:
                    sample(kind, (128, 128), "No eligible examples", "absent")
        if fam == "indirect":
            cx = (1 if rec["light"][0] < 0 else -1) * (0.45 + 0.04 * (rec["index"] % 4))
            x, y = project(rec, [cx, 0.95, 3.11])
            sample(
                "Recess back",
                (x, y),
                f"Roof blocks direct path to key. Y={t[y, x]:.6g}, misses {count('zero_miss_n')}, dim negative outliers {count('dim_negative')}",
                "present" if t[y, x] > 0.0001 else "uncertain",
            )
            x, y = project(rec, [cx - 0.59 * np.sign(cx), 0, 2.78])
            if pid == "indirect-library":
                # The projected location hits the right upright. This is the
                # visible floor in the same shadow, by the 32-spp normal.
                x, y = 76, 157
            up = float(data32["normal"][y, x, 1])
            sample(
                "Cast shadow",
                (x, y),
                f"Recess floor beside occluder. Y={t[y, x]:.6g}, up normal={up:.4f}, shadow-mask support {count('shadow_n')}, zero dark {count('zero_dark_n')}, correctly dark {count('correct_dark')}",
                "present" if up > 0.98 and t[y, x] < 0.01 else "uncertain",
            )
        if fam == "glass":
            p = next(obj[1] for obj in rec["shapes"] if obj[3] == "glass")
            sample(
                "Refractor",
                project(rec, p),
                "Dielectric sphere, IOR 1.47. Area key visible to sampled transport paths",
            )
            # Locate receiver highlights near the glass using world-up guide normals.
            x, y = project(rec, [p[0], 0, p[2]])
            yy, xx = np.indices(t.shape)
            near = ((xx - x) ** 2 + (yy - y) ** 2 < 55**2) & (data32["normal"][..., 1] > 0.98)
            yy, xx = np.unravel_index(np.argmax(np.where(near, t, -np.inf)), t.shape)
            a, b = [float(refs[key][yy, xx] @ LUMA) for key in ("A", "B")]
            sample(
                "Focused light on floor",
                (xx, yy),
                f"A/B Y={a:.5g}/{b:.5g}, surrounding receiver median {np.median(t[near]):.5g}",
                "present" if near.any() and min(a, b) > np.median(t[near]) * 1.4 else "uncertain",
            )
        if fam == "outdoor":
            y, x = np.unravel_index(np.argmax(t), t.shape)
            p = [float(cases[0][f"Y_p{k}"]) for k in (1, 50, 99, 99.9)]
            h = next(r for r in hdr if r["parent"] == pid)
            sample(
                "Environment highlight",
                (x, y),
                f"Y p1/50/99/99.9 {p}, target over 4 {h['target_over_n']} px, energy removed {h['removed_pct']}%, peak RGB {refs['mean'].max():.5g}",
            )
        if fam == "texture":
            from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

            z = data32["depth"]
            ratio = (maximum_filter(z, 25) - minimum_filter(z, 25)) / np.maximum(z, 0.01)
            v = uniform_filter(t * t, 19) - uniform_filter(t, 19) ** 2
            inner = (ratio < 0.05) & (minimum_filter(abs(data32["normal"][..., 2]), 65) > 0.999)
            inner[:32] = inner[-32:] = False
            inner[:, :32] = inner[:, -32:] = False
            y, x = np.unravel_index(np.argmax(np.where(inner, v, -np.inf)), v.shape)
            sample(
                "Texture interior",
                (x, y),
                f"25 px relative depth range {ratio[y, x]:.4f}, 19 px luminance SD {np.sqrt(max(v[y, x], 0)):.5g}",
                "present" if inner.any() and v[y, x] > 1e-6 else "uncertain",
            )
        if fam == "thin":
            a, b = data["normal"], data32["normal"]
            # A short mean normal suggests rays hit differently oriented surfaces. Require that
            # signal at both budgets before selecting a thin-feature example.
            mixed = (np.linalg.norm(a, axis=-1) < 0.92) & (np.linalg.norm(b, axis=-1) < 0.92)
            rr, cc = np.indices(t.shape)
            mixed &= (abs(cc - 128) < 80) & (abs(rr - 128) < 42)
            y, x = np.unravel_index(
                np.argmax(np.where(mixed, abs(data["depth"] - data32["depth"]), -1)), t.shape
            )
            sample(
                "Thin edge",
                (x, y),
                f"Mixed normals {a[y, x].tolist()}, {b[y, x].tolist()}, depth {data['depth'][y, x]:.4f} / {data32['depth'][y, x]:.4f}",
                "present" if mixed.any() else "uncertain",
            )
        page(views, 160).save(out / (pid + "-crops.png"))
    save_csv(out / "pilot-coverage.csv", rows)
    print(out, len(rows), "features")


if __name__ == "__main__":
    make()
