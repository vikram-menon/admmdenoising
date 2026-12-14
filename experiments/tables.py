"""Generate the eight paper tables from recorded comparisons and paired predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from admmdenoising.core.weights import penalty_map, sample_scores

from . import paired
from .figures import data, load_case


def combined(pattern, seed="mean"):
    """Select the paired reference, both sample counts and the requested fit average."""
    d = data(pattern)
    return d[(d.reference == "mean") & (d.spp == "both") & (d.training_seed == seed)]


def layouts(assets):
    """Count layouts rather than repeated observations in the two generations of data."""
    base = assets / "data/renders"
    rows = []
    for stage, key in zip(
        ["training", "development", None, "held_out"], ["train", "dev", "audit", "test"]
    ):
        pilot = len(list((base / stage).glob("*/manifest.json"))) if stage else 0
        main = len(list((base / "v2" / (key + "-v2")).glob("*/manifest.json")))
        rows.append([key, pilot, main])
    return pd.DataFrame(rows, columns=["split", "pilot", "main"])


def transfer():
    """Compare pooled against scalar at each denoiser's selected scalar penalty."""
    d = data("E06/*/transfer.csv")
    return d[(d.reference == "mean") & (d.scope == "all") & (d.spp == 0)][
        ["model", "rho", "baseline_q", "candidate_q", "gain_q"]
    ]


def training():
    """Use each fit's own one-pass and scalar scores for its relative improvements."""
    rows = []

    def emit(split, values, arm, rho, seed="mean"):
        """Add one row with gains expressed as percentages of the matching baseline."""
        q = values[arm]
        gain = lambda base: 100 * (1 - q / values[base])
        rows.append([split, arm, rho, seed, q, gain("O"), gain("S") if arm in ("P", "F") else None])

    dev = combined("E09/e09s*/analysis/method-means.csv.gz").set_index("method").q
    values = {"O": dev["MS/O"], "S": dev["MS/S@0.5"], "P": dev["MS/P@0.5"]}
    for arm in "SP":
        emit("dev", values, arm, 0.5)
    for seed in ["all", "62026", "62027", "62028"]:
        values = combined("E11/*/summary.csv", seed).set_index("arm").q
        for arm in ["F1", "S", "F", "P"] if seed == "all" else ["P"]:
            emit("test", values, arm, 1 if arm == "F1" else 0.5, seed)
    tuned = combined("E13/*/test-v2/summary.csv")
    values = dict(zip(tuned.arm.str.split("@").str[0], tuned.q))
    for arm in "SP":
        emit("test", values, arm, 0.35)
    return pd.DataFrame(rows, columns="split arm rho seed q gain_vs_once gain_vs_scalar".split())


def placement(assets):
    """Pair shuffled, shifted and aligned maps with the E11 scalar baseline by scene."""
    scenes = paired.check_trained_pooling()
    # Moving a map preserves its mean observation coefficient. Rebuild one per frame.
    coeff = []
    for case in data("E12/*/test-v2/maps.csv.gz").case.unique():
        b, _ = load_case(case, assets)
        score = sample_scores(b["samples"], b["normal"], b["depth"], b["albedo"], 0.01)
        w = penalty_map(score["pooled-relative"], 0.5, 0.9)
        coeff.append((1 / (1 + w.astype(float))).mean())
    # Use the same scene draws across methods so each difference stays paired.
    draws = np.random.default_rng(74011).integers(0, 20, (10000, 20))
    rows = []
    for key in ["S", "shuffle-12026", "shift-64-64", "P"]:
        diff = scenes[key] - scenes.S
        low, high = np.percentile(diff.to_numpy()[draws].mean(axis=1), [2.5, 97.5])
        rows.append(
            dict(
                method=key,
                mean_lambda=1 / 1.5 if key == "S" else np.mean(coeff),
                q=scenes[key].mean(),
                delta=diff.mean(),
                low=low,
                high=high,
            )
        )
    for row in combined("E12/*/test-v2/effects.csv").itertuples():
        rows.append(
            dict(
                method=row.contrast,
                gain_pct=row.q_gain,
                gain_lo=row.q_gain_lo,
                gain_hi=row.q_gain_hi,
            )
        )
    return pd.DataFrame(rows)


def flags():
    """Aggregate pixel flags over 120 frames after averaging training seeds."""
    result = []
    for label, pattern, field, arms in [
        ("frozen", "E10/*/test-v2/regional.csv", "group", ["raw", paired.O, paired.S, paired.W]),
        ("trained", "E11/*/summary.csv", "arm", ["O", "S", "P"]),
    ]:
        d = combined(pattern, "all").set_index(field).loc[arms]
        for arm, row in d.iterrows():
            counts = [row[k] for k in ["output_pos", "new_pos", "output_neg", "new_neg"]]
            result.append([label, arm, *counts])
    return pd.DataFrame(result, columns="model method bright new_bright dark new_dark".split())


def export(assets, output):
    """Write tables only after verifying the main numerical anchors against the final report."""
    tables = [
        layouts(assets),
        transfer(),
        paired.check_locked_results(),
        paired.check_rendering_error(assets),
        training(),
        placement(assets),
        flags(),
        paired.check_timing_trials(),
    ]
    np.testing.assert_array_equal(tables[0][["pilot", "main"]].sum(), [17, 90])
    np.testing.assert_allclose(tables[2].q.iloc[2:4], [0.55735, 0.53577], atol=5e-6, rtol=0)
    np.testing.assert_allclose(tables[3].mse, [-27.03, 26.17, -29.63, -3.96], atol=0.005)
    np.testing.assert_allclose(
        tables[4].q.iloc[[0, 1, 5, -1]], [0.40552, 0.38895, 0.41062, 0.40663], atol=5e-6, rtol=0
    )
    np.testing.assert_allclose(tables[5].mean_lambda.iloc[1], 0.67100, atol=5e-6)
    np.testing.assert_allclose(tables[6].bright.iloc[[0, 3, -1]], [87394, 37512, 6248.3], atol=0.05)
    output.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(tables, 1):
        frame.to_csv(output / f"table_{index:02}.csv", index=False, float_format="%.10g")
