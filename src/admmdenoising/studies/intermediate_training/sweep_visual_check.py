"""Identify every plotted example independently and verify its saved linear inputs."""

import sys
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.studies.bright_dark_errors.metrics import display_rgb

from .data import check, digest, immutable, load, read_json, read_rows, sha256, targets, verify
from .sweep_design import OUT, SEEDS, WORK
from .sweep_grid import GROUPS


def check_crops(source, figures):
    """Independently recover each selected crop and validate its linear pixels."""
    selection = {
        r["group"]: r["rho"] for r in read_rows(source / "selection.csv") if r["solver"] == "S"
    }
    entries = {r["case"]: r for r in read_json(OUT / "run.json")["entries"]}
    files = {}
    for label in ["controls", *sorted(set(selection.values()))]:
        path = OUT / "controls.csv.gz" if label == "controls" else OUT / label / "per-case.csv.gz"
        for r in read_rows(path):
            if r["reference"] != "mean" or (label == "controls" and r["solver"] != "single"):
                continue
            g = next(
                g for g, desc in GROUPS.items() if desc == (r["distribution"], r["conditioning"])
            )
            if label == "controls" or selection[g] == label:
                files[g, r["case"], int(r["training_seed"]), r["solver"]] = r
    checks = {}
    for r in read_rows(figures / "crops.csv"):
        g = r["group"]
        m = {"F": "firefly", "P": "pooled"}[r["focus"]]
        rank = {"Best": 0, "Typical": 29, "Worst": 59}[r["classification"]]
        gaps = {
            name: np.array(
                [
                    float(files[g, name, s, m]["q"]) - float(files[g, name, s, "scalar"]["q"])
                    for s in SEEDS
                ]
            )
            for name in entries
        }
        # Rank cases by the average change across the three training fits before choosing an
        # individual prediction to display.
        key = sorted(entries, key=lambda p: (gaps[p].sum() / 3, p))[rank]
        seed = SEEDS[np.argmin(abs(gaps[key] - gaps[key].sum() / 3))]
        check(
            (key, seed, selection[g]) == (r["case"], int(r["training_seed"]), r["rho"]),
            "Numerical choice",
        )
        check(
            abs(float(r["shown_delta"]) - gaps[key][SEEDS.index(seed)]) < 1e-12
            and abs(float(r["seed_mean_delta"]) - gaps[key].mean()) < 1e-12,
            key,
        )
        e = entries[key]
        images = {"raw": load(e, "dev-v2")["beauty"], "ref": targets(e, "dev-v2")["mean"]}
        for method in ("single", "scalar", "firefly", "pooled"):
            a = files[g, key, seed, method]
            with np.load(a["prediction"], allow_pickle=False) as data:
                x = data[a["array"]]
            check(digest(x) == a["prediction_sha256"], method)
            images["once" if method == "single" else method] = x
        t = images["ref"]

        def squared(name):
            """Compute squared luminance error against the shared target."""
            return np.square(np.einsum("ijk,k->ij", images[name] - t, LUMA))

        y, x = np.unravel_index(np.argmax(abs(squared(m) - squared("scalar"))), t.shape[:2])
        x0, y0 = np.clip([x - 32, y - 32], 0, 192)
        check([x, y, x0, y0] == [int(r[c]) for c in ("x", "y", "x0", "y0")], key)
        sl = np.s_[y0 : y0 + 64, x0 : x0 + 64]
        for name, im in images.items():
            check(
                digest(im) == r[name + "_sha256"]
                and digest(np.rint(display_rgb(im[sl]) * 255).astype("uint8"))
                == r[name + "_crop_display"],
                key,
            )
            check(abs(float(r[name + "_crop_mae"]) - abs(im[sl] - t[sl]).mean()) < 1e-12, key)
        checks[g + "-" + m + "-" + r["classification"]] = key
    check(len(checks) == 24, "Missing visual comparison")
    return checks


def main(mode):
    """Verify figure manifests and replay the recorded case choices."""
    source, figures = OUT / "analysis", OUT / "figures"
    if mode == "preview":
        source = max(WORK.glob("preview-*"), key=lambda p: p.stat().st_mtime)
        figures = WORK / "figure-preview"
    examples = check_crops(source, figures)
    panels = {}
    for manifest in ("figures.json", "placement.json"):
        if (figures / manifest).exists():
            for name, h in read_json(figures / manifest)["files"].items():
                panels[name] = verify(figures / name, h)
    immutable(
        figures / "checks.json",
        dict(
            command=sys.orig_argv,
            source=sha256(Path(__file__)),
            verified_images=144,
            examples=examples,
            files=panels,
        ),
    )
    print(len(examples), "crops,", len(panels), "figures")


if __name__ == "__main__":
    main(sys.argv[1])
