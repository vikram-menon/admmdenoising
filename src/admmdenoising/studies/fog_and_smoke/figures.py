"""Matched E14 panels and a scene-by-scene accounting plot. Native RGB pixels are never interpolated."""

from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.bright_dark_errors.metrics import display_rgb
from admmdenoising.studies.held_out_test import data as d

from .metrics import ARMS, extrema
from .run import write_bytes
from .source import SPLITS, C
from .tables import export

NAVY = "#142E42"
MUTED = "#425F72"
TEAL = "#007464"
PAPER = "#F5F8FA"
BRIGHT = "#BC4C18"
DARK = "#2169A7"
LOW = np.array([28, 89, 158])
HIGH = np.array([206, 74, 16])
ZERO = np.array([241, 244, 243])
PURPLE = np.array([71, 41, 103])
GREEN = np.array([33, 194, 158])
CFG = C["diagnostics"]


@lru_cache(None)
def font(size, bold):
    """Load the shared panel typeface at the requested size and weight."""
    return ImageFont.truetype(
        str(Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")), size
    )


def text(draw, x, y, label, size=17, color=NAVY, bold=False, align="lt"):
    """Position a label in the panel coordinate system."""
    draw.text((x, y), label, font=font(size, bold), fill=color, anchor=align)


def scale(x, negative, zero, positive):
    """Interpolate from the neutral color toward the appropriate signed endpoint."""
    f = np.clip(x, -1, 1)[..., None]
    return np.rint(
        zero + np.maximum(f, 0) * (positive - zero) + np.maximum(-f, 0) * (negative - zero)
    ).astype("uint8")


def signed(errors):
    """Map signed errors onto a common diverging scale."""
    return scale(errors / CFG["error_display_limit"], LOW, ZERO, HIGH)


def weights(w):
    """Map penalties to the fixed purple-to-green display range."""
    return scale((w - 0.075) / 1.35, PURPLE, PURPLE, GREEN)


def rgb(v):
    """Quantize display RGB only when preparing the figure."""
    return np.rint(display_rgb(v) * 255).astype("uint8")


def tile(canvas, v, x, y, n=192):
    """Enlarge pixels by replication so small artifacts remain visible."""
    canvas.paste(Image.fromarray(v).resize((n, n), Image.Resampling.NEAREST), (x, y))


def write_figure(folder, name, im, verify):
    """Save a panel or compare every pixel with its earlier rendering."""
    from io import BytesIO

    b = BytesIO()
    im.save(b, format="PNG")
    if verify:
        with Image.open(folder / name) as old:
            assert np.array_equal(np.asarray(old), np.asarray(im)), name
    else:
        write_bytes(folder / name, b.getvalue())
    return dict(path=name, width=im.width, height=im.height, sha256=d.sha256(folder / name))


def panels(folder, src, cases, split, parent, spp, verify):
    """Build matched panels for one scene and retain the selected crop coordinates."""
    rows = {
        (r["repeat"], r["arm"]): r
        for r in cases
        if r["reference"] == "mean"
        and r["split"] == split
        and r["parent"] == parent
        and r["spp"] == spp
    }
    assert len(rows) == 9
    changes = {r: rows[r, "F"]["excess_total"] - rows[r, "O"]["excess_total"] for r in (1, 2, 3)}
    rep = min(changes, key=lambda i: (-changes[i], i))
    case = rows[rep, "F"]["case"]
    entry = src.readers[split].by_case[case]
    y, z, targets, _, _, w = src.load(entry)
    target = targets["mean"]
    tau = np.maximum(0.02, 0.5 * (target @ LUMA))
    errors = {k: (v - target) @ LUMA for k, v in dict(raw=y, **z).items()}
    # Show only the magnitude outside the common tolerance band. Small errors inside it contribute
    # zero excess regardless of sign.
    excess = {k: np.maximum(np.abs(v) - tau, 0) for k, v in errors.items()}
    change = excess["F"] - excess["O"]
    assert abs(fsum(change.ravel()) - changes[rep]) < 1e-9
    data = dict(
        split=split,
        parent=parent,
        spp=spp,
        repeat=rep,
        case=case,
        reference="mean",
        frame_delta=changes[rep],
        **{"delta_r" + str(k): v for k, v in changes.items()},
    )
    for a in ARMS:
        for field in (
            "q",
            "rgb_rmse",
            "output_pos",
            "output_neg",
            "excess_pos",
            "excess_neg",
            "excess_total",
        ):
            data[a + "_" + field] = rows[rep, a][field]
    name = f"{parent}-{spp:02d}spp.png"
    boxes = extrema(change, CFG["crop"])
    canvas = Image.new("RGB", (1464, 1110), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1464, 109), fill=NAVY)
    split_label = "Exposed test" if split == d.TEST else "Earlier audit"
    text(draw, 22, 14, f"{split_label}   /   {case}    ·    F − O", 26, "white", True)
    text(draw, 1440, 19, "POST HOC     /     E14", 17, "#B5E1DA", True, "rt")

    def trio(k, fmt):
        """Format the same field in fixed arm order for this repeat."""
        return "  /  ".join(format(rows[rep, a][k], fmt) for a in ARMS)

    text(
        draw,
        22,
        57,
        "Full frame     O / S / F      •      q   "
        + trio("q", ".4f")
        + "       •       bright   "
        + trio("output_pos", ",")
        + "       •       dark   "
        + trio("output_neg", ","),
        18,
        "white",
    )
    text(
        draw,
        22,
        83,
        f"Absolute excess    {trio('excess_total', '.3f')}      •      Δ {changes[rep]:+.3f}"
        "      •      64 × 64 windows on the mean reference      •      coordinates from top left",
        16,
        "#C7E8E5",
    )
    cols = [18 + 205 * i for i in range(7)]
    locator = Image.fromarray(rgb(target)).resize((192, 192), Image.Resampling.LANCZOS)
    selections = []
    for i, (which, box) in enumerate(boxes.items()):
        xx, yy = box["x"], box["y"]
        area = np.s_[yy : yy + 64, xx : xx + 64]
        offset = 123 + i * 492
        color = BRIGHT if i == 0 else DARK
        title = (
            ("Largest increase" if i == 0 else "Largest decrease")
            if box["present"]
            else "No " + which
        )
        text(
            draw,
            18,
            offset,
            title + f"     Δ excess  {box['delta']:+.5f}      ·      x {xx}    y {yy}",
            19,
            color,
            True,
        )
        text(
            draw,
            1440,
            offset + 2,
            "Same pixels in both rows     /     3× nearest neighbor",
            16,
            MUTED,
            False,
            "rt",
        )
        top = offset + 55
        for x, label in zip(
            cols,
            (
                "Locator",
                "Raw y",
                "O   One pass",
                "S   Scalar K8",
                "F   Firefly K8",
                "Mean target",
                "F   Weight W",
            ),
        ):
            text(draw, x, offset + 31, label, 16, NAVY, True)
        canvas.paste(locator, (cols[0], top))
        left, up = cols[0] + round(0.75 * xx), top + round(0.75 * yy)
        draw.rectangle((left, up, left + 47, up + 47), outline="black", width=4)
        draw.rectangle((left + 1, up + 1, left + 46, up + 46), outline="#FFDE58", width=2)
        for x, im in zip(cols[1:], [y, z["O"], z["S"], z["F"], target]):
            tile(canvas, rgb(im[area]), x, top)
        tile(canvas, weights(w[area]), cols[6], top)
        bottom = top + 219
        text(draw, 18, bottom + 12, "Signed error", 18, NAVY, True)
        text(draw, 18, bottom + 41, "Linear luminance", 16, MUTED)
        g = np.tile(np.linspace(-0.1, 0.1, 188), (14, 1))
        canvas.paste(Image.fromarray(signed(g)), (18, bottom + 74))
        text(draw, 18, bottom + 95, "−0.10         0        +0.10", 15, MUTED)
        text(draw, 18, bottom + 128, "Blue is too dark.", 15, DARK, True)
        text(draw, 18, bottom + 153, "Orange is too bright.", 15, BRIGHT, True)
        patch = {}
        for x, (a, err) in zip(cols[1:], errors.items()):
            text(draw, x, bottom - 22, a + "   error", 15, MUTED, True)
            tile(canvas, signed(err[area]), x, bottom)
            patch[a + "_bright"] = int((err[area] > tau[area]).sum())
            patch[a + "_dark"] = int((err[area] < -tau[area]).sum())
            patch[a + "_excess"] = fsum(excess[a][area].ravel())
        left = cols[5]
        text(draw, left, bottom - 21, "Patch", 16, NAVY, True)
        for x, k in zip((left + 144, left + 245, left + 385), ("Bright", "Dark", "Excess")):
            text(draw, x, bottom - 21, k, 16, NAVY, True, "rt")
        for j, a in enumerate(errors):
            y0 = bottom + j * 29 + 8
            text(draw, left, y0, a, 17, NAVY, True)
            for x, v in zip(
                (left + 144, left + 245, left + 385),
                (patch[a + "_bright"], patch[a + "_dark"], f"{patch[a + '_excess']:.4f}"),
            ):
                text(draw, x, y0, str(v), 17, NAVY, False, "rt")
        canvas.paste(
            Image.fromarray(weights(np.tile(np.linspace(0.075, 1.425, 388), (13, 1)))),
            (left, bottom + 136),
        )
        text(draw, left, bottom + 156, "0.075", 15, MUTED)
        text(draw, left + 190, bottom + 156, "W    0.75", 15, MUTED, False, "mt")
        text(draw, left + 388, bottom + 156, "1.425", 15, MUTED, False, "rt")
        selections.append(dict(**data, figure=name, window=which, **box, **patch))
    file = write_figure(folder, name, canvas, verify)
    return selections, dict(
        **file,
        case=case,
        split=split,
        boxes=boxes,
        frame_delta=changes[rep],
        caption=f"{split_label}, {case}. Largest increase and decrease in integrated excess. "
        "Fixed display exposure and shared signed-error and W scales.",
    )


def plot(folder, contributions, verify):
    """Show each scene's contribution separately within its split."""
    vals = {
        (r["split"], r["group"], r["contrast"], r["sign"]): r["net"]
        for r in contributions
        if r["reference"] == "mean" and r["spp"] == "both"
    }
    im = Image.new("RGB", (1840, 1140), "white")
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 112), fill=NAVY)
    text(draw, 32, 18, "Which scenes account for the change in outlier counts?", 33, "white", True)
    text(
        draw,
        32,
        73,
        "Net pixels per scene across six images    /    Mean reference    /    Bars show firefly K8 minus one pass    /    Negative values mean fewer errors",
        20,
        "#DFEEEF",
    )
    text(draw, 1806, 25, "E14    /    POST HOC", 17, "#AFDFD3", True, "rt")
    for j, split in enumerate(SPLITS):
        x = 30 + j * 914
        title = "Exposed test" if j == 0 else "Earlier audit"
        text(draw, x, 137, title, 26, NAVY, True)
        text(draw, x + 860, 143, "20 scenes     •     120 images", 17, MUTED, False, "rt")
        for k, (sign, label) in enumerate((("pos", "Bright"), ("neg", "Dark"))):
            dx = x + 243 + 315 * k
            text(draw, dx + 62, 189, label + "    F − O", 17, BRIGHT if not k else DARK, True)
            text(draw, dx + 300, 189, "F − S", 16, MUTED, True, "rt")
        text(draw, x, 189, "Parent scene", 17, MUTED, True)
        ps = sorted(
            {
                key[1]
                for key in vals
                if key[0] == split and key[1] not in ("all", "surfaces", "volumes")
            },
            key=lambda p: (not p.startswith("media-"), p),
        )
        assert len(ps) == 20
        for i, p in enumerate(ps + ["volumes", "surfaces", "all"]):
            y = 222 + 35 * i + (10 if i >= 20 else 0)
            if i in (0, 1, 20) or i % 2 == 0 or i == 21:
                draw.rectangle(
                    (x - 6, y - 6, x + 868, y + 27), fill="#E1F3EF" if i in (0, 1, 20) else PAPER
                )
            emphasis = i < 2 or i >= 20
            description = {"volumes": "Both volumes", "surfaces": "Other 18", "all": "All 20"}.get(
                p, p
            )
            text(draw, x, y, description, 17, TEAL if i in (0, 1, 20) else NAVY, emphasis)
            for k, s in enumerate(("pos", "neg")):
                dx = x + 243 + 315 * k
                value = vals[split, p, "F-O", s]
                ctrl = vals[split, p, "F-S", s]
                color = BRIGHT if not k else DARK
                if i < 20:
                    zero = dx + 58
                    draw.line((zero, y - 4, zero, y + 24), fill="#899BA7")
                    if value:
                        end = zero + int(np.sign(value)) * max(1, round(abs(value) * 0.041))
                        assert dx <= end <= dx + 187
                        draw.rectangle((min(zero, end), y + 4, max(zero, end), y + 16), fill=color)
                text(draw, dx + 239, y, f"{value:+,}" if value else "0", 17, color, emphasis, "rt")
                text(draw, dx + 307, y, f"{ctrl:+,}" if ctrl else "0", 16, MUTED, emphasis, "rt")
    text(
        draw,
        30,
        1066,
        "O   Frozen FFDNet once          S   Scalar K8          F   Firefly K8          /          Same linear bar scale throughout. Small nonzero bars occupy at least one pixel.",
        18,
        NAVY,
        True,
    )
    text(
        draw,
        30,
        1100,
        "Each scene contributes three repeats at 8 spp and three at 32 spp. Totals sum signed scene changes within each split. The shaded volume scenes are shown individually.",
        17,
        MUTED,
    )
    return dict(
        **write_figure(folder, "contributions.png", im, verify),
        caption="Separate signed scene contributions for exposed test and earlier audit, F−O bars and F−S counts.",
    )


def figures(folder, src, cases, contributions, verify=False):
    """Produce or verify panels, plots and the crop manifest together."""
    manifest = [plot(folder, contributions, verify)]
    selections = []
    for split in SPLITS:
        for p in C["volumes"][split]:
            for spp in (8, 32):
                rows, record = panels(folder, src, cases, split, p, spp, verify)
                manifest.append(record)
                selections.extend(rows)
    assert len(manifest) == 9 and len(selections) == 16
    if verify:
        assert manifest == d.read(folder / "figures.json")
    else:
        d.write(folder / "figures.json", manifest, replace=True)
    return export(folder, "crops.csv", selections, verify)
