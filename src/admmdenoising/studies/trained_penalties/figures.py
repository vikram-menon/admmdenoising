"""Render E11 scene effects and deterministic, matched linear-error diagnostics."""

import io
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.bright_dark_errors.metrics import crop_box, display_rgb
from admmdenoising.studies.held_out_test.data import (
    Reader,
    check,
    digest,
    hashes,
    now,
    read,
    rows,
    sha256,
    table,
    write,
)

from .sources import SEEDS, TEST, hash_bytes, load, path

PAPER, INK, GRAY, GRID = "#ffffff", "#12283a", "#476073", "#d6e1e6"
GOOD, BAD, LIGHT = "#00766e", "#b9451b", "#eff5f7"
FONTS = [Path("C:/Windows/Fonts") / ("segoeui" + suffix + ".ttf") for suffix in ("", "b")]
ORDER = ("P-S", "P-O")
NAMES = ("Raw", "Mean reference", "One pass  O", "Scalar  S", "Pooled  P")
CAP = 0.05


@lru_cache(None)
def font(n, bold=False):
    """Load the registered regular or bold font at the requested pixel size."""
    return ImageFont.truetype(str(FONTS[int(bold)]), n)


def label(d, xy, text, size=22, fill=INK, bold=False, anchor="lm"):
    """Position a label with the panel's shared typography."""
    d.text(xy, text, fill=fill, font=font(size, bold), anchor=anchor)


def select(deltas):
    """Case sort precedes nearest-fit selection. Ties take the lowest numbered fit."""
    assert all(set(z) == set(SEEDS) for z in deltas.values())
    ordered = sorted((float(np.mean([z[s] for s in SEEDS])), case) for case, z in deltas.items())
    for rank, i in (
        ("Best", 0),
        ("Lower median", (len(ordered) - 1) // 2),
        ("Worst", len(ordered) - 1),
    ):
        avg, case = ordered[i]
        # Choose the fit closest to the case's average effect so one unusually successful seed
        # cannot determine the example.
        s = min(SEEDS, key=lambda k: (abs(deltas[case][k] - avg), k))
        yield dict(
            rank=rank,
            order=i + 1,
            case=case,
            training_seed=s,
            mean_delta=avg,
            fit_delta=deltas[case][s],
        )


def scene_plot(scene):
    """Draw per-scene changes and retain the numeric coordinates behind the chart."""
    im = Image.new("RGB", (1640, 1270), PAPER)
    d = ImageDraw.Draw(im)
    label(d, (48, 55), "Where does the pooled loop reduce error?", 40, bold=True)
    label(
        d,
        (48, 110),
        "E11    /    20 exposed scenes    /    Mean of 3 fits, 3 repeats and both sample counts    /    Lower q is better",
        24,
        GRAY,
    )
    label(d, (48, 185), "Scene", 25, bold=True)
    for i, r in enumerate(scene):
        y = 274 + 44 * i
        if (i // 2) % 2 == 0:
            d.rectangle((30, y - 21, 1610, y + 21), fill=LIGHT)
        label(d, (48, y), r["parent"], 22)
    spec = []
    for j, (title, field) in enumerate(
        (("Pooled minus scalar", "P_minus_S"), ("Pooled minus one pass", "P_minus_O"))
    ):
        left = 385 + 620 * j
        diffs = [float(r[field]) for r in scene]
        scale = max(abs(np.array(diffs)))
        tick = next(
            t
            for t in (
                0.001,
                0.002,
                0.005,
                0.01,
                0.02,
                0.025,
                0.05,
                0.1,
                0.15,
                0.2,
                0.25,
                0.5,
                1.0,
                2.0,
            )
            if 4 * t >= scale
        )
        lo = min(-1, int(np.floor(min(diffs) / tick)))
        hi = max(1, int(np.ceil(max(diffs) / tick)))

        def pos(x):
            """Map a measured effect onto the plot's horizontal scale."""
            return left + round(442 * (x / tick - lo) / (hi - lo))

        label(d, (left, 181), title, 26, bold=True)
        for k in range(lo, hi + 1):
            x = pos(k * tick)
            d.line((x, 253, x, 1132), fill=GRID if k else GRAY, width=1 if k else 3)
            label(d, (x, 228), f"{k * tick:.3f}".rstrip("0").rstrip("."), 18, GRAY, anchor="mm")
        for i, x in enumerate(diffs):
            y = 274 + 44 * i
            color = GOOD if x < 0 else BAD
            d.line((pos(0), y, pos(x), y), fill=color, width=4)
            d.ellipse((pos(x) - 6, y - 6, pos(x) + 6, y + 6), fill=color)
            label(d, (left + 565, y), f"{x:+.5f}", 21, color, True, "rm")
        label(
            d,
            (left, 1174),
            f"Mean  {np.mean(diffs):+.5f}     ·     {sum(x < -1e-7 for x in diffs)}/20 lower",
            23,
            bold=True,
        )
        spec.append(dict(field=field, deltas=diffs, limits=[lo * tick, hi * tick]))
    label(
        d,
        (48, 1228),
        "Δq = pooled − comparator. Each axis has its own scale. Teal indicates lower error and orange indicates higher error.",
        21,
        GRAY,
    )
    return im, spec


def show(x):
    """Convert linear RGB to an eight-bit display image."""
    return Image.fromarray(np.rint(display_rgb(x) * 255).astype("uint8"))


def heat(error):
    """Map reconstruction error to the panel's fixed color scale."""
    a = np.clip(error / CAP, 0, 1)
    palette = np.array(
        [[10, 21, 38], [54, 52, 111], [162, 59, 104], [241, 111, 50], [255, 236, 151]]
    )
    rgb = np.stack([np.interp(a, np.linspace(0, 1, 5), p) for p in palette.T], axis=-1)
    return Image.fromarray(np.rint(rgb).astype("uint8"))


def archive(r):
    """Recover an archived prediction from its recorded file and array key."""
    p = Path(r["prediction"])
    check(p, r["archive_sha256"])
    with np.load(p, allow_pickle=False) as f:
        image = f[r["array"]]
    assert digest(image) == r["prediction_sha256"]
    return image


def crops(contrast, chosen, reader, lookup):
    """Render identical regions across each selected contrast and record crop details."""
    im = Image.new("RGB", (1440, 1460), PAPER)
    d = ImageDraw.Draw(im)
    name = "scalar ADMM" if contrast == "P-S" else "one pass"
    label(d, (38, 45), "Pooled ADMM compared with " + name, 36, bold=True)
    label(
        d,
        (38, 93),
        "E11    /    Exposed scenes    /    Cases ranked by full-frame Δq across fits    /    Each crop shows the nearest fit",
        22,
        GRAY,
    )
    for i, col in enumerate(NAMES):
        label(d, (485 + 207 * i, 146), col, 22, INK, True, "mm")
    records = []
    for row, choice in enumerate(chosen):
        case, seed = choice["case"], choice["training_seed"]
        e = reader.by_case[case]
        target = reader.targets(e)["mean"]
        r = {a: lookup[case, seed, a] for a in "OSP"}
        assert all(rr["target_sha256"] == digest(target) for rr in r.values())
        raw = reader.load(e)["beauty"]
        assert all(rr["input_digest"] == digest(raw) for rr in r.values())
        images = {"Raw": raw, "Reference": target, **{a: archive(rr) for a, rr in r.items()}}
        x, y, x0, y0, change = crop_box(images[contrast[-1]], images["P"], target, size=64)
        records.append(
            dict(
                contrast=contrast,
                **choice,
                x=x,
                y=y,
                x0=x0,
                y0=y0,
                width=64,
                height=64,
                change_squared_luma=change,
                reference_sha256=digest(target),
                error_max=CAP,
                **{a + "_sha256": digest(z) for a, z in images.items()},
            )
        )
        top = 175 + 404 * row
        d.line((38, top - 8, 1402, top - 8), fill=GRID, width=2)
        label(d, (38, top + 29), choice["rank"] + f"   ·   {choice['order']}/120", 25, bold=True)
        label(d, (38, top + 80), e["parent"], 23, bold=True)
        label(d, (38, top + 114), f"{e['spp']} spp    ·    repeat {e['repeat']}", 21, GRAY)
        label(d, (38, top + 172), f"Mean Δq    {choice['mean_delta']:+.6f}", 22, bold=True)
        label(d, (38, top + 209), f"Fit {seed}     {choice['fit_delta']:+.6f}", 21)
        label(d, (38, top + 282), f"64 × 64 at ({x0}, {y0})", 20, GRAY)
        label(d, (38, top + 331), "Top     Fixed display", 20, GRAY)
        label(d, (38, top + 361), "Base   |Luminance error|", 20, GRAY)
        for i, (a, z) in enumerate(images.items()):
            left = 389 + 207 * i
            crop = z[y0 : y0 + 64, x0 : x0 + 64]
            im.paste(show(crop).resize((192, 192), Image.Resampling.NEAREST), (left, top))
            if a == "Reference":
                locator = show(target).resize((192, 192), Image.Resampling.LANCZOS)
                box = ImageDraw.Draw(locator)
                l, t = round(x0 * 0.75), round(y0 * 0.75)
                box.rectangle((l, t, l + 47, t + 47), outline="black", width=4)
                box.rectangle((l + 1, t + 1, l + 46, t + 46), outline="#71ffff", width=2)
                im.paste(locator, (left, top + 196))
            else:
                err = np.abs((crop.astype(float) - target[y0 : y0 + 64, x0 : x0 + 64]) @ LUMA)
                im.paste(heat(err).resize((192, 192), Image.Resampling.NEAREST), (left, top + 196))
    label(
        d,
        (38, 1422),
        "Cyan box marks location in the reference. Shared absolute error scale",
        21,
        GRAY,
    )
    label(d, (919, 1422), "0", 20, anchor="rm")
    im.paste(heat(np.tile(np.linspace(0, CAP, 340), (20, 1))), (934, 1412))
    label(d, (1291, 1422), "≥ 0.05", 20)
    return im, records


def generate(run, verify=False):
    """Build or verify the scene plot, matched crops and figure manifest."""
    h, v = load(run)
    out = path(run)
    reader = Reader(TEST)
    assert reader.cases == v["cases"]
    scene = [
        r
        for r in rows(out / "joint-parents.csv")
        if r["spp"] == "both" and r["reference"] == "mean"
    ]
    assert len(scene) == 20
    lookup, deltas = {}, {c: {} for c in ORDER}
    for r in rows(out / "per-case.csv.gz"):
        if r["reference"] == "mean" and r["arm"] in ("P", "O", "S"):
            lookup[r["case"], int(r["training_seed"]), r["arm"]] = r
    for (case, s, a), r in lookup.items():
        if a == "P":
            for c in ORDER:
                deltas[c].setdefault(case, {})[s] = float(r["q"]) - float(
                    lookup[case, s, c[-1]]["q"]
                )
    images = {}
    images["parents.png"], axes = scene_plot(scene)
    records = []
    for c in ORDER:
        assert len(deltas[c]) == 120
        images[c + ".png"], data = crops(c, list(select(deltas[c])), reader, lookup)
        records.extend(data)
    spec = dict(
        lock=h,
        fonts=hashes(FONTS),
        figures={},
        parent_axes=axes,
        crops=records,
        display="Unit exposure Reinhard then sRGB. Absolute linear luminance errors clipped at 0.05 for display.",
        selection="Full-frame case Δq averaged over fits. Ranks 1, 60, 120. Nearest fit. Peak absolute change in squared luma error.",
    )
    for name, im in images.items():
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        p = out / "figures" / name
        if not verify:
            p.parent.mkdir(parents=True, exist_ok=True)
            temp = p.with_suffix(".tmp")
            temp.write_bytes(buf.getvalue())
            temp.replace(p)
        check(p, hash_bytes(buf.getvalue()))
        spec["figures"][name] = dict(sha256=sha256(p), width=im.width, height=im.height)
    if verify:
        assert read(out / "figures.json")["manifest"] == spec
        assert list(rows(out / "crops.csv")) == [{k: str(x) for k, x in r.items()} for r in records]
    else:
        table(out / "crops.csv", records)
        write(
            out / "figures.json",
            dict(
                manifest=spec,
                utc=now(),
                command=sys.orig_argv,
                source=sha256(source_file("e11_figures.py")),
            ),
            replace=True,
        )
    return spec


if __name__ == "__main__":
    from .run import failure

    try:
        print(generate(sys.argv[1])["figures"])
    except BaseException:
        failure(sys.argv[1])
        raise
