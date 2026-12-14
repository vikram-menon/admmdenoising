"""Procedural Mitsuba scenes for the denoising experiment."""

import math

FAMILIES = ("glossy", "cornell", "rooms")


def layouts():
    """Enumerate split-specific variants, reserving held-out scenes outside Cornell."""
    for family in FAMILIES:
        yield {"id": f"{family}-dev", "family": family, "split": "development", "variant": 0}
        for variant in range(1, 5):
            yield {
                "id": f"{family}-train-{variant}",
                "family": family,
                "split": "training",
                "variant": variant,
            }
        if family != "cornell":
            yield {"id": f"{family}-held", "family": family, "split": "heldout", "variant": 5}


def scene_dict(mi, layout, resolution, glossy_light_scale=1.0):
    """Build a Mitsuba scene with deterministic geometry and lighting for this variant."""
    family = layout["family"]
    index = layout["variant"]
    shift = (0, -0.24, 0.17, -0.36, 0.31, 0.43)[index]
    tint = (1, 0.86, 1.10, 0.94, 1.18, 0.80)[index]
    lift = (0, 0.13, -0.13, 0.25, -0.24, 0.32)[index]
    transform = mi.ScalarTransform4f

    def rgb(values):
        """Wrap three linear channel values as a Mitsuba RGB spectrum."""
        return {"type": "rgb", "value": list(values)}

    def diffuse(values):
        """Use the supplied color as diffuse reflectance."""
        return {"type": "diffuse", "reflectance": rgb(values)}

    def rough(values, alpha):
        """Define glossy plastic with Beckmann roughness alpha."""
        return {
            "type": "roughplastic",
            "diffuse_reflectance": rgb(values),
            "alpha": alpha,
            "distribution": "beckmann",
        }

    def rect(center, x_axis, y_axis, material, radiance=None):
        # The rectangle spans [-1, 1] along each local axis.
        """Orient a rectangle by two half-edges and optionally attach an area light."""
        # The order of the edges determines which way an attached light faces.
        normal = (
            x_axis[1] * y_axis[2] - x_axis[2] * y_axis[1],
            x_axis[2] * y_axis[0] - x_axis[0] * y_axis[2],
            x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0],
        )
        length = math.sqrt(sum(value * value for value in normal))
        matrix = [[x, y, n / length, t] for x, y, n, t in zip(x_axis, y_axis, normal, center)]
        shape = {
            "type": "rectangle",
            "to_world": transform([*matrix, [0, 0, 0, 1]]),
            "bsdf": material,
        }
        if radiance is not None:
            shape["emitter"] = {"type": "area", "radiance": rgb(radiance)}
        return shape

    def sphere(center, radius, material):
        """Place a sphere with the given material in world coordinates."""
        return {"type": "sphere", "center": center, "radius": radius, "bsdf": material}

    white = diffuse((0.64, 0.65, 0.67))
    dark = diffuse((0.23, 0.24, 0.26))
    red = diffuse((0.58, 0.12 * tint, 0.10))
    green = diffuse((0.13, 0.49 * tint, 0.17))
    camera = (shift * 0.4, 1.43 + lift * 0.3, -2.8)
    target = (0, 1.18, 2.4 if family == "rooms" else 1.5)
    scene = {
        "type": "scene",
        "integrator": {
            "type": "aov",
            "aovs": "albedo:albedo,normal:sh_normal,depth:depth",
            "beauty": {"type": "path", "max_depth": 12, "rr_depth": 5},
        },
        "sensor": {
            "type": "perspective",
            "fov": 43 if family == "rooms" else 42,
            "to_world": transform.look_at(origin=camera, target=target, up=(0, 1, 0)),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": {
                "type": "hdrfilm",
                "width": resolution,
                "height": resolution,
                "pixel_format": "rgb",
                "component_format": "float32",
                "rfilter": {"type": "box"},
            },
        },
    }
    floor = rough((0.32, 0.30, 0.27), 0.085) if family == "glossy" else white
    scene.update(
        {
            "floor": rect((0, 0, 1.5), (2, 0, 0), (0, 0, -4.5), floor),
            "ceiling": rect((0, 3, 1.5), (2, 0, 0), (0, 0, 4.5), white),
            "back": rect((0, 1.5, 6), (-2, 0, 0), (0, 1.5, 0), white),
            "front": rect((0, 1.5, -3), (2, 0, 0), (0, 1.5, 0), white),
            "left": rect((-2, 1.5, 1.5), (0, 1.5, 0), (0, 0, 4.5), red),
            "right": rect((2, 1.5, 1.5), (0, 1.5, 0), (0, 0, -4.5), green),
        }
    )

    if family == "glossy":
        power = 105 * tint / glossy_light_scale**2
        width = 0.13 * glossy_light_scale
        scene.update(
            {
                "key": rect(
                    (-0.61 + shift, 2.90 + lift * 0.1, 0.00 + lift),
                    (width, 0, 0),
                    (0, 0, width),
                    dark,
                    (power, power * 0.92, power * 0.78),
                ),
                "glossy_sphere": sphere(
                    (-0.61 + shift, 0.74, 1.18 + lift),
                    0.74,
                    rough((0.37, 0.21 * tint, 0.13), 0.036 + index * 0.008),
                ),
                "blue_sphere": sphere(
                    (0.79 - shift * 0.4, 0.61, 1.77 - lift),
                    0.61,
                    rough((0.15, 0.30, 0.48 * tint), 0.095 + index * 0.01),
                ),
                "bounce_panel": rect(
                    (0.02, 1.17 + lift, 3.34),
                    (-0.90, 0, 0),
                    (0, 0.56, 0),
                    rough((0.67, 0.70, 0.74), 0.045),
                ),
            }
        )
    elif family == "cornell":
        scene["key"] = rect(
            (shift, 2.97, 0.74 + lift),
            (0.58, 0, 0),
            (0, 0, 0.49),
            dark,
            (13 * tint, 12 * tint, 11 * tint),
        )
        for name, center, scale, angle, color in (
            (
                "tall",
                (-0.69 + shift, 0.78, 1.65 + lift),
                (0.41, 0.78, 0.43),
                -18 + 5 * index,
                (0.61, 0.58 * tint, 0.52),
            ),
            (
                "low",
                (0.69 + shift / 2, 0.40, 0.86 - lift),
                (0.54, 0.40, 0.43),
                22 - 5 * index,
                (0.42, 0.49, 0.59 * tint),
            ),
        ):
            scene[name] = {
                "type": "cube",
                "to_world": transform.translate(center)
                @ transform.rotate((0, 1, 0), angle)
                @ transform.scale(scale),
                "bsdf": diffuse(color),
            }
    else:
        door_left = -0.58 + shift
        door_right = 0.72 + shift
        doorway_top = 2.06 + lift / 2
        for name, lo, hi, bottom, top in (
            ("partition_left", -2, door_left, 0, 3),
            ("partition_right", door_right, 2, 0, 3),
            ("lintel", door_left, door_right, doorway_top, 3),
        ):
            scene[name] = rect(
                ((lo + hi) / 2, (bottom + top) / 2, 2.15),
                (-(hi - lo) / 2, 0, 0),
                (0, (top - bottom) / 2, 0),
                white,
            )
        scene.update(
            {
                "key": rect(
                    (shift, 2.96, -0.61 + lift),
                    (0.52, 0, 0),
                    (0, 0, 0.43),
                    dark,
                    (11 * tint, 12 * tint, 13 * tint),
                ),
                "recess_side": rect((0.74 + shift, 0.99, 4.88), (0, 0.99, 0), (0, 0, 0.92), dark),
                "recess_top": rect((0.13 + shift, 1.98, 4.88), (0.61, 0, 0), (0, 0, 0.92), dark),
                "target": sphere(
                    (-0.15 + shift, 0.43, 4.24 + lift), 0.43, diffuse((0.44 * tint, 0.40, 0.35))
                ),
            }
        )
    return scene
