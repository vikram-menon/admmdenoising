"""Independent E05 compositions. Coordinates in world units, y up, camera at negative z.

Each entry is one parent, not a camera/material variation. The common studio fittings
and primitive builders are reused across parents. The occupancy strings give the
background-to-foreground ground plans, not different seeds of one furnished scene.
"""

from math import cos, pi, sin
from pathlib import Path

import numpy as np

# name, floor plan (back to front), camera x/y, yaw of construction axes, key x/z
PLANS = {
    "diffuse": [
        ("loading-bay", "22..4/.1..4/...11", 1.7, 2.8, 8, -1, -1.2),
        ("corner-store", "4..33/2...1/11...", -1.4, 2, -9, 1.3, -1),
        ("crossing", "..3../..2../12121/..2..", 2.7, 3.4, 24, 1, 0.1),
        ("monument", "..4../.323./..1../1...1", -0.8, 1.45, 0, -1.8, -0.8),
        ("terrace", "43332/.2221/..111", 2.1, 3, -14, -0.6, -2),
        ("split-arcade", "4.4.4/...../3...3/.1...", -2.4, 2.1, 13, 1, -0.3),
        ("hall-of-steps", "1..4./2..3./3..2./4..1.", 0.4, 3.6, -20, -1.1, -2),
        ("ziggurat", "..3../.242./.121./1...1", 2, 2.45, 18, 1.9, 0.2),
        ("maze-end", "444.4/..1.2/2.1../2.333", -1.3, 3.6, -6, -1.2, 0.4),
        ("well", "32223/2...2/2...2/21112", 0.8, 3.8, 4, 0, -1),
    ],
    "glossy": [
        ("pinball", "3...3/.o.o./..o../1...1", -0.9, 2.6, -4, -1.3, 0.8),
        ("totem", "4...1/.2.o./..b..", 1.5, 1.55, 13, 0.8, -0.5),
        ("funnel", ".343./.1.1./o...o/..b..", -2.2, 2.8, 21, -0.5, -0.8),
        ("billiards", "..o../.o.o./o.o.o/...1.", 1.2, 3.4, -9, 1.9, -0.4),
        ("goblets", "2..4./.b..o/..1..", -0.3, 1.5, 15, -0.3, 0.1),
        ("turntable", "..4.4/.b.../...o./1...1", 2.1, 2.5, -18, -1.6, -1),
        ("balance", "1.o.1/.333./.o.o.", -1.7, 2.3, 4, -0.7, -1.4),
        ("gallery", "44.22/1..o./.b..1", 0.6, 2.2, 9, -1.2, -1.8),
        ("cluster", "o...4/.ob../..o.1/.1...", -1.9, 2.4, -17, 1, 0.4),
        ("lab", "2.4.2/.o.../..1.b", 0.9, 1.3, 3, 0.4, -1.6),
        ("sundial", "..3.o/1.b../..1.1", 2.3, 3.1, 16, 1.4, -1),
    ],
    "glass": [
        ("prisms", "g...2/.1.../...g.", 0.8, 2.3, 32, -1.8, -1),
        ("lens", "...2./.g.../...../....1", 1.2, 3.25, -6, -1.35, 0.85),
        ("beads", "...3./g.g.g/.1...", -0.4, 2.25, 10, 1, 1),
        ("aquarium", "..4../.ggg./...../1...2", 2.4, 2.75, -13, -1.6, 0.9),
        ("droplets", "1..g./.g.../...g1", -0.8, 2.6, 0, -1.45, 1.2),
        ("wedge", "..g.3/.1.../g...1", 1.3, 1.9, 15, 1.7, 0.55),
        ("pendulum", "3.g../....2/.g.1.", -1.8, 2.1, -11, 0.6, 1.4),
        ("collector", "g.1.g/.g.g./..2..", 0.3, 3.6, -20, -1.2, 1.3),
        ("portal", "4.g.4/...../..g..", -0.3, 1.7, 22, 1.4, 0.7),
        ("vitrine", ".332./..g../1...g/...1.", 1.2, 2.4, -8, 0.45, 0.6),
    ],
    "emitter": [
        ("beacon", "o.3.1/..o../.1..o", -0.4, 1.65, 12, 0.4, -0.8),
        ("kiln", "333.4/1.o../..2.1", 1.7, 2.3, -21, -1, 0.7),
        ("lanterns", "o.4.o/.1.2./.o...", -1.9, 2.9, 17, 1.2, -1.2),
        ("reflector", "2.3../.o.11/..b..", 2.6, 2.6, 11, -1.7, -1.2),
        ("runway", ".4..2/o...o/..1../3..1.", -0.1, 1.5, -16, 1.8, -1),
        ("jewels", "1.1../.b.o./..1.o", 1.3, 2.8, 26, -0.2, -1.9),
        ("signal", ".32.4/..o../1..o.", -1.7, 1.9, -9, 0.75, -0.6),
        ("theater", "..2../o.1.o/2...2/.o...", 0.65, 2.15, 5, -1.1, -1.4),
        ("chamber", "2.4../o..o./1...3", 1.9, 1.3, 0, -0.3, -0.8),
        ("alcoves", "4.3.4/.o.1./..b.o", -1.5, 3.05, -24, -1.2, -1.4),
    ],
    "indirect": [
        ("vault", "...2./.3.../....1", 0.6, 2.15, 3, -1.8, -1.8),
        ("crypt", "1.4../....2/.11..", -0.9, 1.7, -12, 1.55, -2),
        ("annex", "3...3/...1./.2...", 1.8, 2.35, 6, -1.5, -1.85),
        ("mezzanine", "..2.4/1..../.2..1", -1.6, 2.6, -6, 1.25, -1.7),
        ("turning-hall", "..1../33.../...21", 2.25, 2.4, 15, -1.6, -1.45),
        ("basement", ".1.2./4..../...1.", -1.8, 1.6, 7, 1.65, -1.8),
        ("side-door", "4...1/..2../..11.", -0.5, 1.85, -17, 1.8, -1.2),
        ("library", "..3.3/1..../....2", 1.3, 1.6, -4, -1.3, -2),
        ("workshop", "21..4/.1.../...2.", -0.25, 1.45, 12, 1.4, -1.7),
        ("underpass", "3...1/....2/1....", 0.2, 1.48, 0, -1.4, -1.85),
        ("shelter", "4.2../3...1/...1.", -0.8, 2.1, -10, 1.7, -1.8),
    ],
    "outdoor": [
        ("quarry", "1..33/.2.2./4..11", 1.6, 2.1, -8, -1, 2),
        ("stone-garden", "3..o./..o.1/o....", 0.8, 1.25, 10, 1.8, 0.3),
        ("court", "4...4/1.o.1/.1...", -1.4, 1.05, -6, -1.5, 0.2),
        ("obelisk", "..4../..3.1/1..o.", 2.45, 1.6, -18, 1, 0.8),
        ("screens", "4.1.2/..3../.2..4", 0.2, 1.8, 26, -1.4, 0.75),
        ("canyon", "43..4/3...3/2...1/1....", -1.1, 1.5, 4, -0.85, 0.7),
        ("plaza", "2..1./.o.3./..o.1", 0.9, 1.2, -15, 1.4, 0.45),
        ("steps", "...4./..33./.222./1111.", -2, 2.75, 14, 1.8, 1.1),
        ("park", "...3./o...2/..o../.1..o", 0.2, 1.9, -8, 0.4, 0.4),
        ("ruin", "44..1/1.2../..1.o", -1.3, 2.3, -24, -1, 0.1),
    ],
    "texture": [
        ("patchwork", "2.4.3/..1../.o..1", 0.8, 2.15, 14, -0.4, -1.2),
        ("tiles", "4321./.1.../..o.2", -2.1, 2.85, 0, 1, -1.1),
        ("linen", "....4/.o.../..22.", 0.3, 1.4, -12, -0.9, -0.8),
        ("fresco", "32..2/.1.1./....o", 1.5, 1.85, 24, 1.8, -1.6),
        ("carpet", ".444./...2./1..o.", -2.3, 2.55, -7, -1, -1.6),
        ("inlay", "1.3.o/.4.../...2.", 0.5, 3.2, 18, 1.6, -0.7),
        ("weave", "33.44/.o.../....1", -0.6, 1.95, -4, -1, -1.2),
        ("the-cube", "....1/.4.2./..1.o", 1.8, 2.3, 9, 0.3, -1.6),
        ("mosaic", "3...1/..o.3/1.2..", -0.8, 1.8, -21, -1.1, -0.4),
        ("parquet", "..44./.2.o./o...1", 1.2, 2.6, 5, 1, -0.5),
    ],
    "thin": [
        ("trellis", "1.4../..2.o/o....", -0.6, 1.75, 16, 1, -1),
        ("reeds", ".4.3./...o./1....", 1.5, 2.3, -3, -1, -1.8),
        ("spokes", "2..4./.o.2./....1", -0.3, 1.45, -15, 1.4, -1.9),
        ("awning", "...44/2.1../.o..1", 2, 2.45, 8, -1.6, -1.3),
        ("rail", "4..22/o.1../...o.", -1.7, 1.6, 11, 1.4, -2.1),
        ("woven", ".4..3/1.o../.1..2", 0.5, 2.4, -23, -1.2, -1.4),
        ("harp", "..3.2/.o.../2...o", -0.4, 1.7, 2, -1.5, -1.4),
        ("pines", "o...3/..4../.2..1", 1.1, 2, -8, 1.8, -1.2),
        ("screen", ".3.4./2..1./..o..", -1.3, 1.5, 6, -1, -1.7),
        ("fan", "4.1.2/.o.o./....2", 1.7, 2.65, -11, 1.7, -1.5),
    ],
    "media": [
        ("fog", ".444./2...2/.1..o", 0.85, 1.8, 5, 1.8, -0.25),
        ("smoke", "4..o./.1..3/..1..", -1.3, 2.4, -13, -1, -0.3),
        ("mist", "33..2/..o../.1..3", 1.7, 1.6, 24, -1.6, -0.1),
        ("haze", ".4.4./.o.../1..21", -0.55, 2.55, -7, 1.6, 0.8),
    ],
    "complex": [
        ("ABeautifulGame", "", 2.6, 3.8, 0, -1.2, -1.9),
        ("ToyCar", "", -2.4, 2.7, 0, 1.5, -1.6),
        ("AntiqueCamera", "", 1.8, 1.7, 0, -2, -0.9),
        ("SheenChair", "", -1.2, 2.05, 0, 1, -1.3),
    ],
}


def recipe(family, i):
    """Build a deterministic layout from a family and its numbered floor plan."""
    name, plan, x, y, yaw, lx, lz = PLANS[family][i]
    pid = family + "-" + name.lower()
    outdoor = family == "outdoor"
    eye = [x, y, -4.9]
    aim = [0, 0.95 if family != "glass" else 0.55, 0.18]
    if name == "ABeautifulGame":
        aim[1] = 0.28
    if family == "complex":
        eye[2] = -4.45
    # Explicit geometry records are hashed independent of radiometry and camera.
    shapes = []

    def box(p, half, mat, angle=0, roll=0):
        """Append a transformed box with the requested material and half-extents."""
        shapes.append(["cube", list(p), list(half), mat, angle, roll])

    def ball(p, radius, mat):
        """Append a spherical object in world coordinates."""
        shapes.append(["sphere", list(p), radius, mat, 0, 0])

    box([0, -0.075, 0], [12 if outdoor else 4.6, 0.075, 9], "floor")
    if not outdoor:
        box([0, 2.5, 3.5], [4.5, 2.5, 0.05], "wall")
        for side in (-1, 1):
            box([side * 4.4, 2.5, -1], [0.05, 2.5, 4.5], "red" if side < 0 else "blue")
        if family == "indirect":
            box([0, 4.6, -1], [4.5, 0.05, 4.5], "wall")
            box([0, 2.3, -5.4], [4.5, 2.3, 0.05], "wall")
    for j, row in enumerate(plan.split("/")):
        for col, tag in enumerate(row):
            if tag == ".":
                continue
            px, pz = (col - 2) * 0.88, 1.47 - j * 0.92
            t = yaw * pi / 180
            u, v = px * cos(t) + pz * sin(t), pz * cos(t) - px * sin(t)
            if tag in "ogb":
                r = {"o": 0.38, "g": 0.42, "b": 0.55}[tag]
                ball([u, r + 0.003, v], r, "glass" if tag == "g" else "polished")
            else:
                h = 0.32 * int(tag)
                mat = ("stone", "red", "blue", "wall")[(i + j + col) % 4]
                if family in ("texture", "glossy", "emitter") and (j + col) % 2 == 0:
                    mat = "pattern" if family == "texture" else "satin"
                box([u, h, v], [0.32, h, 0.34], mat, yaw)
    if family == "indirect":
        # Low closed-back cupboard. Its overhang cuts off the high key from
        # the visible back. A black insert and an apron give darkness controls.
        side = 1 if lx < 0 else -1
        cx, cz = side * (0.45 + 0.04 * (i % 4)), 2.26
        width = 0.88 + 0.05 * (i % 3)
        box([cx, 1.54, cz], [width, 0.065, 0.96], "stone")
        box([cx, 0.74, 3.16], [width, 0.74, 0.05], "wall")
        for sign in (-1, 1):
            box([cx + sign * width, 0.77, cz], [0.04, 0.77, 0.95], "stone")
        box([cx + 0.41 * side, 0.18, 3.09], [0.25, 0.18, 0.012], "black")
        box([cx - 0.3 * side, 0.22, 2.42], [0.17, 0.22, 0.22], "stone", yaw + 17)
    if family == "thin":
        for j in range(16 + i):
            a = (j - (15 + i) / 2) * 0.132
            roll = (j - (15 + i) / 2) * 3 if i in (2, 6, 9) else (-1) ** j * (4 + i)
            box(
                [a, 1.26 + 0.12 * sin(j), -1.47 - 0.21 * sin(i + j * 0.3)],
                [0.0025 + 0.0018 * (j % 4), 0.58 + 0.38 * cos(j * 0.65), 0.003],
                "blue" if j % 3 else "red",
                0,
                roll,
            )
        box([0, 0.42, -1.5], [1.8, 0.022, 0.021], "stone", yaw)
    half, power = (0.64, 14.0)
    if family == "glossy":
        half, power = (0.09 + 0.01 * (i % 3), 310.0)
    if family == "glass":
        half, power = (0.37, 68.0)
    if family == "emitter":
        half, power = (0.036, 2100.0)
    if family == "indirect":
        half, power = (0.51, 18.0)
    light = [lx, 3.72 + 0.12 * (i % 5), lz, half, power]
    return dict(
        id=pid,
        parent=pid,
        index=i,
        family=family,
        template="open-sky" if outdoor else "closed-interior" if family == "indirect" else "studio",
        floor_plan=plan,
        shapes=shapes,
        camera=[eye, aim, 43 if family != "complex" else 40],
        light=None if outdoor else light,
        sky=[lx, lz, 18 + 5 * i] if outdoor else None,
        mesh=name if family == "complex" else None,
        medium=0.15 + 0.08 * i if family == "media" else None,
        integrator="volpath" if family == "media" else "path",
    )


def rgb(x):
    """Represent a linear RGB triple as a Mitsuba color specification."""
    return {"type": "rgb", "value": list(x)}


def sky(mi, param):
    # Original floating-point lat/long panoramas, lower hemisphere and sun included.
    """Generate the environment map from light position and intensity."""
    x, z, power = param
    v, u = np.mgrid[0:256, 0:512]
    # Sample at texel centers and convert the panorama's downward row direction to latitude
    # increasing toward the sky.
    lat = (0.5 - (v + 0.5) / 256) * pi
    lon = (u + 0.5) * 2 * pi / 512
    field = np.maximum(np.sin(lat), 0)[..., None]
    color = (0.08 + field**0.45) * np.array([0.55, 0.78, 1.25])
    spot = np.exp(
        310 * (np.cos(lon - x) * np.cos(lat) * cos(z * 0.44) + np.sin(lat) * sin(z * 0.44) - 1)
    )
    color += spot[..., None] * power * np.array([1, 0.84, 0.63])
    color += 0.22 * np.exp(-(((lat - 0.14) / 0.11) ** 2))[..., None]
    return {"type": "envmap", "bitmap": mi.Bitmap(color.astype("f"))}


def build(mi, rec, root, depth=12):
    """Translate a stored recipe and its meshes into a Mitsuba scene."""
    T = mi.ScalarTransform4f
    i, f = rec["index"], rec["family"]
    eye, aim, fov = rec["camera"]
    scene = {
        "type": "scene",
        "integrator": {
            "type": "aov",
            "aovs": "albedo:albedo,normal:sh_normal,depth:depth",
            "beauty": {"type": rec["integrator"], "max_depth": depth, "rr_depth": 5},
        },
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "to_world": T.look_at(origin=eye, target=aim, up=(0, 1, 0)),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": {
                "type": "hdrfilm",
                "width": 256,
                "height": 256,
                "rfilter": {"type": "box"},
                "pixel_format": "rgb",
                "component_format": "float32",
            },
        },
    }
    colors = dict(
        stone=(0.26, 0.22, 0.2),
        wall=(0.61, 0.6, 0.53),
        red=(0.68, 0.21 + 0.02 * i, 0.095),
        blue=(0.08, 0.27, 0.52),
        floor=(0.49, 0.53, 0.51),
        black=(0.0, 0.0, 0.0),
    )

    def material(m):
        """Map a recipe material label to its optical properties."""
        if m == "glass":
            return {"type": "dielectric", "int_ior": 1.47, "ext_ior": 1.0}
        if m == "pattern" or (f == "texture" and m in ("floor", "wall")):
            return {
                "type": "roughplastic",
                "alpha": 0.08 + 0.035 * (i % 5),
                "diffuse_reflectance": {
                    "type": "checkerboard",
                    "color0": rgb((0.12, 0.28, 0.36)),
                    "color1": rgb((0.84, 0.61, 0.21)),
                    "to_uv": mi.ScalarTransform3f().scale([30 + i * 2, 23 + i * 2]),
                },
            }
        if m in ("polished", "satin") or (m == "floor" and f in ("glossy", "emitter")):
            return {
                "type": "roughplastic",
                "alpha": (0.025 + 0.005 * i if m == "polished" else 0.105 + 0.009 * i),
                "diffuse_reflectance": rgb(
                    (0.18, 0.28, 0.37) if m == "polished" else (0.38, 0.24, 0.15)
                ),
            }
        return {"type": "diffuse", "reflectance": rgb(colors[m])}

    for j, (kind, p, s, m, a, b) in enumerate(rec["shapes"]):
        obj = {"type": kind, "bsdf": material(m)}
        if kind == "sphere":
            obj.update(center=p, radius=s)
        else:
            obj["to_world"] = (
                T.translate(p) @ T.rotate([0, 1, 0], a) @ T.rotate([0, 0, 1], b) @ T.scale(s)
            )
        scene[f"obj{j}"] = obj
    if rec["light"]:
        x, y, z, w, p = rec["light"]
        scene["key"] = {
            "type": "rectangle",
            "to_world": T.translate([x, y, z]) @ T.rotate([1, 0, 0], 90) @ T.scale(w),
            "emitter": {"type": "area", "radiance": rgb((p, p * 0.94, p * 0.83))},
        }
    if rec["sky"]:
        scene["sky"] = sky(mi, rec["sky"])
    if rec["medium"]:
        scene["fog"] = {
            "type": "cube",
            "to_world": T.translate([0, 1.85, 0.2]) @ T.scale([3.5, 1.84, 2.95]),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                "sigma_t": rec["medium"],
                "albedo": rgb((0.7, 0.78, 0.85)),
            },
        }
    if rec["mesh"]:
        for j, item in enumerate(rec["parts"]):
            scene[f"external{j}"] = {
                "type": "ply",
                "filename": str((Path(root) / item["file"]).resolve()),
                "bsdf": {
                    "type": "twosided",
                    "bsdf": {
                        "type": "roughplastic",
                        "alpha": item["roughness"],
                        "diffuse_reflectance": rgb(item["color"]),
                    },
                },
            }
    return scene
