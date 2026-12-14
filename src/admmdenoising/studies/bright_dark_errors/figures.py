"""Deterministic E08 64-pixel matched crop panels with pixel-level provenance."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.sample_statistics.engine import digest

from .archive import (
    CFG,
    REPORT,
    ROOT6,
    RUN,
    check,
    load,
    read_plan,
    read_rows,
    sha256,
    write_json,
)
from .metrics import crop_box, display_rgb
from .report import table

EX = CFG["examples"]
TITLES = {
    "frozen": "Frozen FFDNet",
    "1k-spatial": "Spatial 1k FFDNet",
    "oidn": "Guided OIDN",
    "optix": "Guided OptiX",
}
INK, MUTED, WHITE = "#152c40", "#485d72", "#ffffff"
TEAL, RUST = "#006a68", "#a33e23"
SCALE, SIZE = 4, EX["crop"]
TILE, X, GAP = SCALE * SIZE, 38, 19
WIDTH = X * 2 + 5 * TILE + 4 * GAP
Y0, STEP = 162, 350


def font(size, bold=False):
    """Resolve a scalable font for reproducible panel labels."""
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path("C:/Windows/Fonts") / name
    if not path.exists():
        from matplotlib.font_manager import FontProperties, findfont

        path = findfont(FontProperties(weight="bold" if bold else "normal"))
    return ImageFont.truetype(str(path), size)


def text(draw, xy, value, size=20, bold=False, fill=INK, anchor="lt"):
    """Place a label at the requested anchor using the shared panel typography."""
    draw.text(xy, value, fill=fill, font=font(size, bold), anchor=anchor)


def select(model, weight, effects):
    """Choose fixed guided examples or rank scenes by weighted minus scalar error."""
    a, b = model + "/" + weight, model + "/scalar"
    parents = {
        r["group"]: float(r["q"]) for r in effects if r["candidate"] == a and r["baseline"] == b
    }
    # Scene ID breaks exact ties so the chosen illustrations survive a change in row order.
    ordered = sorted(parents, key=lambda p: (parents[p], p))
    check(len(ordered) == 20, "Ranking parents")
    ranks = {p: i + 1 for i, p in enumerate(ordered)}
    if model in EX["guided"]:
        labels = [("Scene", p) for p in EX["parents"]]
    else:
        labels = [
            ("Best", ordered[0]),
            ("Median", ordered[EX["median_rank"] - 1]),
            ("Worst", ordered[-1]),
        ]
    return [(label, p, ranks[p], parents[p]) for label, p in labels]


def images(run, e, model, weight, rows):
    """Load aligned predictions, observations and targets for the chosen case."""
    bundle, refs = load(e, run["scenes"])
    a = {"raw": bundle["beauty"]}
    path = ROOT6 / model / "locked" / e["case"] / "arrays.npz"
    with np.load(path, allow_pickle=False) as f:
        for solver in ("single", "scalar", weight):
            r = rows[e["case"], model + "/" + solver]
            check(path.as_posix() == r["prediction"], path)
            data = f[r["array"]]
            check(digest(data) == r["prediction_sha256"], path)
            a[solver] = data
    a["reference"] = refs["mean"]
    return a


def row_image(canvas, i, info, arrays, model, weight, entry, scene):
    """Draw a matched crop row and record its source coordinates and pixel digests."""
    label, parent, rank, dq = info
    x, y, x0, y0, delta = crop_box(arrays["scalar"], arrays[weight], arrays["reference"], SIZE)
    ytop = Y0 + i * STEP
    draw = ImageDraw.Draw(canvas)
    color = TEAL if dq < 0 else RUST
    text(draw, (X, ytop), f"{label}   /   {parent}", 23, True)
    text(draw, (X + 510, ytop + 2), f"Rank {rank} of 20     Parent Δq  {dq:+.5f}", 20, True, color)
    text(
        draw,
        (WIDTH - X, ytop + 3),
        f"Peak ({x}, {y})     Crop ({x0}, {y0})",
        19,
        False,
        MUTED,
        "rt",
    )
    yimg = ytop + 40
    record = dict(
        filename=f"{model}-{weight}.png",
        row=i + 1,
        label=label,
        model=model,
        weight=weight,
        center=CFG["centers"][model],
        parent=parent,
        case=entry["case"],
        spp=entry["spp"],
        repeat=entry["repeat"],
        first_seed=scene["first"],
        last_seed=scene["last"],
        target="mean",
        rank=rank,
        delta_q=dq,
        peak_x=x,
        peak_y=y,
        x0=x0,
        y0=y0,
        width=SIZE,
        height=SIZE,
        peak_delta_squared=delta,
        raster_y=yimg,
    )
    for j, (key, a) in enumerate(arrays.items()):
        ximg = X + j * (TILE + GAP)
        v = a[y0 : y0 + SIZE, x0 : x0 + SIZE]
        pixels = np.rint(display_rgb(v) * 255).astype(np.uint8)
        tile = Image.fromarray(pixels).resize((TILE, TILE), Image.Resampling.NEAREST)
        canvas.paste(tile, (ximg, yimg))
        # Registration ticks sit outside the raster. They do not cover measured pixels.
        tx, ty = ximg + (x - x0) * SCALE + 2, yimg + (y - y0) * SCALE + 2
        for xx in (ximg - 5, ximg + TILE + 1):
            draw.rectangle((xx, ty - 1, xx + 3, ty + 1), fill=INK)
        draw.rectangle((tx - 1, yimg - 5, tx + 1, yimg - 2), fill=INK)
        lum = float(a[y, x].astype(float) @ LUMA)
        text(draw, (ximg + TILE // 2, yimg + 8 + TILE), f"Y   {lum:.5f}", 19, False, MUTED, "mt")
        column = "weighted" if key == weight else key
        record[column + "_peak_y"] = lum
        record[column + "_crop_sha256"] = digest(pixels)
    return record


def main():
    """Build the comparison panels and save the case selection behind each row."""
    run = read_plan()
    effects = [
        r
        for r in read_rows(REPORT / "group-effects.csv.gz")
        if r["scope"] == "parent" and r["spp"] == "0" and r["reference"] == "mean"
    ]
    rows = {
        (r["case"], r["arm"]): r
        for r in read_rows(REPORT / "per-case.csv.gz")
        if r["reference"] == "mean" and r["spp"] == "8" and r["repeat"] == "1"
    }
    manifest = dict(
        plan=sha256(RUN),
        shared_exposure=1,
        encoding="Reinhard per component then sRGB, rounded to uint8",
        scale=SCALE,
        interpolation="nearest",
        raster_x=[X + j * (TILE + GAP) for j in range(5)],
        ordering="ascending parent mean delta q then parent ID. Median rank 10 of 20.",
        peak="row-major first argmax of absolute change in squared luminance error",
        units="zero-based pixels from upper left. Y is linear luminance at the ticks.",
        figures={},
    )
    selections = [*EX["ranked"], *((m, "pooled") for m in EX["guided"])]
    with table("crops.csv") as save:
        for model, weight in selections:
            selected = select(model, weight, effects)
            canvas = Image.new("RGB", (WIDTH, Y0 + STEP * 3 + 25), WHITE)
            d = ImageDraw.Draw(canvas)
            text(
                d,
                (X, 25),
                TITLES[model] + "     /     " + weight.capitalize() + " vs scalar",
                32,
                True,
            )
            text(
                d,
                (WIDTH - X, 32),
                f"K = 8     ρ = {CFG['centers'][model]:g}     α = 0.9",
                23,
                True,
                MUTED,
                "rt",
            )
            text(
                d,
                (X, 76),
                "8 spp, repeat 1    •    64 × 64 at 4×    •    Shared exposure    •    Ticks mark the largest absolute change in squared luminance error",
                20,
                False,
                MUTED,
            )
            for j, title in enumerate(
                ["Raw", "Direct", "Scalar", weight.capitalize(), "Reference (A+B)/2"]
            ):
                text(d, (X + j * (TILE + GAP) + TILE // 2, 117), title, 22, True, INK, "mt")
            for i, selection in enumerate(selected):
                case = selection[1] + "/08spp-r1"
                e = next(e for e in run["cases"] if e["case"] == case)
                scene = run["scenes"][e["parent"]]["files"]["input-08spp-r1.npz"]
                a = images(run, e, model, weight, rows)
                record = row_image(canvas, i, selection, a, model, weight, e, scene)
                save(record)
            dst = REPORT / record["filename"]
            tmp = dst.with_suffix(".pending")
            canvas.save(tmp, format="PNG")
            tmp.replace(dst)
            manifest["figures"][dst.name] = sha256(dst)
            print(model, selected)
    manifest["crops_sha256"] = sha256(REPORT / "crops.csv")
    write_json(REPORT / "figures.json", manifest)


if __name__ == "__main__":
    main()
