"""Recompute the paired effects and variance decomposition used in the paper."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "evidence"
RESULTS = ROOT / "report/followups/E10/e10-20261212-locked/test-v2"

W = "matched/frozen/k8/firefly"
S = "matched/frozen/k8/scalar"
O = "frozen/single"


def check_locked_results():
    """Recompute Table 3 and the tests from the locked comparisons and image scores."""
    path = RESULTS.parent / "analysis-plan.json"
    assert (
        sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text().split()[0]
    )
    pairs = json.loads(path.read_text(encoding="utf8"))["comparisons"]
    assert pairs["primary"] == [W, S]
    scores = pd.read_csv(
        RESULTS / "per-case.csv.gz",
        float_precision="round_trip",
        usecols=[
            "parent",
            "case",
            "spp",
            "repeat",
            "reference",
            "group",
            "training_seed",
            "q",
            "rgb_rmse",
            "raw_rgb_rmse",
            "status",
        ],
    )
    assert len(scores) == 3 * 120 * 38 and scores.status.eq("ok").all()
    assert scores.raw_rgb_rmse.gt(0).all()
    np.testing.assert_allclose(scores.q, scores.rgb_rmse / scores.raw_rgb_rmse, rtol=0, atol=1e-12)
    x = scores[scores.reference == "mean"]
    assert not x.duplicated(["case", "group", "training_seed"]).any()
    assert x.groupby("case").size().eq(38).all() and x.case.nunique() == 120
    # Average training scores, never predictions. Each method has the same six
    # observations per scene, three at each sample count.
    images = x.groupby(["parent", "spp", "repeat", "group"])[["q", "rgb_rmse"]].mean()
    assert images.groupby(level=["parent", "spp", "group"]).size().eq(3).all()
    budgets = images.groupby(level=["parent", "spp", "group"]).mean()
    scenes = budgets.groupby(level=["parent", "group"]).mean()
    q = scenes.q.unstack("group").sort_index()
    assert len(q) == 20 and q.notna().all().all()
    main = budgets.q.groupby(level=["group", "spp"]).mean().unstack("spp")
    main = main.join(scenes.groupby(level="group").mean())
    main["rgb_rmse"] *= 1000
    order = ["raw", O, S, W, "drunet/single", "bm3d/single", "oidn/single", "optix/single"]
    table = main.loc[order].copy()
    print("Table 3. q at 8 and 32 spp, mean q, and 1000 times RGB RMSE")
    print(main.loc[order].to_string(float_format=lambda a: f"{a:.9f}"))

    # Enumerate the sign orbit by successively doubling the vector of sums.
    # The first element is the observed sum, accumulated in exactly the same order.
    tests = pd.read_csv(RESULTS / "tests.csv", index_col="contrast", float_precision="round_trip")
    p = {}
    for name in ("primary", "a", "b", "c", "d", "f"):
        a, b = pairs[name]
        sums = np.zeros(1)
        for value in q[a] - q[b]:
            sums = np.concatenate((sums + value, sums - value))
        assert len(sums) == tests.at[name, "orbit"] == 2**20
        p[name] = float(np.mean(np.abs(sums) >= abs(sums[0])))
        assert p[name] == tests.at[name, "p_exact"]
    assert tests.at["e", "status"] == "deferred" and tests.at["e", "p_for_holm"] == 1
    # Keep the deferred endpoint in the six-test family when applying Holm's correction.
    secondary = pd.Series({**p, "e": 1.0}).drop("primary").sort_values()
    adjusted = (secondary * np.arange(6, 0, -1)).cummax().clip(upper=1).drop("e")
    np.testing.assert_allclose(adjusted, tests.loc[adjusted.index, "p_holm"], rtol=0, atol=1e-14)
    print("Exact p", p, "Holm-adjusted secondary p", adjusted.to_dict())
    draws = np.random.default_rng(74010).integers(0, 20, size=(10000, 20))
    a, b = (q[k].to_numpy()[draws].mean(axis=1) for k in (W, S))
    gain = 100 * (1 - q[W].mean() / q[S].mean())
    print(
        "Primary change",
        (q[W] - q[S]).mean(),
        np.percentile(a - b, [2.5, 97.5]),
        "gain (%)",
        gain,
        np.percentile(100 * (1 - a / b), [2.5, 97.5]),
    )
    for spp in (8, 32):
        by_spp = budgets.xs(spp, level="spp").q.unstack("group").sort_index()
        delta = by_spp[W] - by_spp[O]
        lo, hi = np.percentile(delta.to_numpy()[draws].mean(axis=1), [2.5, 97.5])
        print(f"{spp} spp, dominance minus once {delta.mean():.5f} [{lo:.5f}, {hi:.5f}]")

    return table.reset_index()


def check_timing_trials():
    """Rebuild Table 8 from timed trials and first-round output scores."""
    folder = RESULTS / "timing"
    trials = pd.read_csv(folder / "timings.csv", float_precision="round_trip")
    errors = pd.read_csv(folder / "native.csv", float_precision="round_trip")
    errors = errors[errors.reference == "mean"]
    keys = ["parent", "key", "repeat"]
    assert len(trials) == 540 and len(errors) == 180
    assert trials.groupby(keys).rep.nunique().eq(3).all()
    paired = trials[trials.rep == 1].merge(
        errors, on=keys + ["input_sha256", "prediction_sha256"], validate="one_to_one"
    )
    assert len(paired) == 180
    for mode in ("native", "stack"):
        x = trials[(trials.spp == 8) & (trials["mode"] == mode)]
        assert x.groupby(["parent", "repeat"]).input_sha256.nunique().eq(1).all()
    times = trials.groupby(keys)[["total_s", "non_render_s"]].median()
    medians = times.groupby(level=["parent", "key"]).median() * 1000
    t = medians.total_s.unstack()
    e = errors.groupby(["parent", "key"]).rgb_rmse.mean().unstack()
    assert t.shape == e.shape == (10, 6) and t.notna().all().all() and e.notna().all().all()
    hits = (t.le(t["raw@32"], axis=0) & e.le(e["raw@32"], axis=0)).sum()
    summary = pd.read_csv(folder / "summary.csv", float_precision="round_trip")
    summary = summary[summary.reference == "mean"].set_index("key").loc[t.columns]
    np.testing.assert_allclose(t.mean(), 1000 * summary.total_s, rtol=0, atol=1e-9)
    np.testing.assert_allclose(e.mean(), summary.rgb_rmse, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(hits, 10 - summary.joint_miss)
    print("Table 8. Times and errors are reduced separately")
    display_hits = hits.astype(str)
    display_hits.loc["raw@32"] = "---"
    print(pd.DataFrame(dict(ms=t.mean(), error_x1000=e.mean() * 1000, hits=display_hits)))
    draws = np.random.default_rng(74010).integers(0, 10, (10000, 10))
    for column in medians:
        values = medians[column].unstack().sort_index()
        delta = values[W + "@8"] - values[S + "@8"]
        print(
            column,
            "difference (ms)",
            delta.mean(),
            np.percentile(delta.to_numpy()[draws].mean(axis=1), [2.5, 97.5]),
        )

    return pd.DataFrame(
        dict(ms=t.mean(), error_x1000=e.mean() * 1000, hits=display_hits)
    ).reset_index()


def check_rendering_error(assets):
    """Separate residual variance from systematic error on archived E10 outputs.

    Work at fixed scene, spp, solver and network. RGB component averages cover
    the full linear image. Assume independent repeats and independent references
    for the same finite-depth target. Never truncate signed estimates of bias^2.
    """
    methods = {O: "O", S: "S", W: "D", "raw": "raw"}
    cols = [
        "case",
        "parent",
        "family",
        "group",
        "spp",
        "repeat",
        "reference",
        "input_sha256",
        "ref_a_sha256",
        "ref_b_sha256",
        "prediction",
        "array",
        "prediction_sha256",
        "rgb_rmse",
    ]
    ledger = pd.read_csv(RESULTS / "per-case.csv.gz", usecols=cols, float_precision="round_trip")
    data = ledger[(ledger.reference == "mean") & ledger.group.isin(methods)]
    assert len(data) == 20 * 2 * 3 * len(methods)
    records, seeds = [], set()
    for scene, rows in data.groupby("parent"):
        folder = assets / "data/renders/v2/test-v2" / scene
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        assert manifest["reference_spp"] == 4096 and manifest["depth"] == 12
        for rec in manifest["files"].values():
            new = set(rec["seeds"])
            assert len(new) == len(rec["seeds"]) and not new.intersection(seeds)
            seeds.update(new)
        refs = []
        for j, key in enumerate(["ref_a_sha256", "ref_b_sha256"], start=1):
            f = folder / f"reference-{j}.npz"
            assert set(rows[key]) == {sha256(f.read_bytes()).hexdigest()}
            with np.load(f) as z:
                refs.append(z["beauty"].astype(float))
        a, b = refs
        t = (a + b) / 2
        # For independent references, the difference and sum have equal variance. Halving the sum
        # divides its variance by four.
        ref_noise = np.mean((a - b) ** 2) / 4
        for (spp, group), repeats in rows.groupby(["spp", "group"]):
            assert sorted(repeats["repeat"]) == [1, 2, 3]
            images = []
            for r in repeats.sort_values("repeat").itertuples():
                filename = "input-" + r.case.split("/")[1] + ".npz"
                assert manifest["files"][filename]["sha256"] == r.input_sha256
                with np.load(assets / r.prediction) as z:
                    image = z[r.array]
                assert sha256(image.tobytes()).hexdigest() == r.prediction_sha256
                p = image.astype(float)
                assert p.shape == (256, 256, 3) and np.isfinite(p).all()
                assert abs(np.sqrt(np.mean((p - t) ** 2)) - r.rgb_rmse) < 1e-10
                images.append(p)
            x = np.stack(images)
            xbar = x.mean(axis=0)
            v = x.var(axis=0, ddof=1).mean()
            # The mean of three independent predictions still contributes one third of their
            # variance. Cross-products of distinct repeats below provide a separate check.
            bias2 = np.mean((xbar - a) * (xbar - b)) - v / 3
            cross = np.mean(
                [
                    np.mean((p - a) * (q - b))
                    for i, p in enumerate(images)
                    for j, q in enumerate(images)
                    if i != j
                ]
            )
            mse = np.mean((x - t) ** 2)
            assert abs(cross - bias2) < 1e-13
            assert abs(mse - v - bias2 - ref_noise) < 1e-13
            records.append(
                dict(
                    scene=scene,
                    family=rows.family.iloc[0],
                    spp=spp,
                    method=methods[group],
                    mse=mse,
                    v=v,
                    bias2=bias2,
                    ref_noise=ref_noise,
                )
            )
    result = pd.DataFrame.from_records(records)
    assert len(result) == 160 and result.scene.nunique() == 20
    print("Verified 480 prediction hashes, 40 references and disjoint seed sets.")
    print("Raw, one call O, scalar S and dominance D. Linear RGB units x 10^6.")
    print(
        (result.groupby(["spp", "method"])[["mse", "v", "bias2", "ref_noise"]].mean() * 1e6)
        .round(5)
        .to_string()
    )
    draws = np.random.Generator(np.random.PCG64(74010)).integers(0, 20, (10_000, 20))
    estimates = []
    for spp in (8, 32):
        frame = result[result.spp == spp].set_index(["scene", "method"])
        values = frame[["mse", "v", "bias2"]].unstack().sort_index() * 1e6
        for base in ("S", "O"):
            d = values.xs("D", axis=1, level="method") - values.xs(base, axis=1, level="method")
            np.testing.assert_allclose(d.mse, d.v + d.bias2, rtol=0, atol=1e-8)
            print(
                spp,
                "D minus",
                base,
                "mean changes",
                d.mean().round(5).to_dict(),
                "scenes with lower values",
                (d < 0).sum().to_dict(),
            )
            interval = np.percentile(d.to_numpy()[draws].mean(axis=1), [2.5, 97.5], axis=0)
            print("95% paired interval endpoints (MSE, variance, squared bias)", interval)
            estimates.append([spp, base, *d.mean(), *interval.ravel()])
            print("Volume changes", d.loc[["media-fog", "media-smoke"]].round(5).to_string())
            print("Other 18 scenes", d[~d.index.str.startswith("media-")].mean().round(5).to_dict())

    return pd.DataFrame(
        estimates,
        columns="spp baseline mse variance bias_squared mse_lo variance_lo bias_lo mse_hi variance_hi bias_hi".split(),
    )


def check_trained_pooling():
    """Tables 5 and 6. Match cases, fits and controls before resampling scenes."""
    folder = ROOT / "report/followups"
    trained = folder / "E11/e11-20261212-155140"
    placement = folder / "E12/e12-20261212-162610/test-v2"
    shuffle, shift = "shuffle-12026", "shift-64-64"
    arms = ["P", shuffle, shift]
    keys = ["parent", "spp", "repeat", "case", "training_seed"]
    fixed = ["input_sha256", "target_sha256", "model_sha256", "c_sha256"]
    fields = (
        keys
        + fixed
        + [
            "reference",
            "conditioning",
            "status",
            "arm",
            "step",
            "sigma_255",
            "rho",
            "q",
            "prediction_sha256",
            "w_sha256",
        ]
    )

    def read_frames(path, methods):
        """Require all fits and the same protocol for every compared arm."""
        d = pd.read_csv(path / "per-case.csv.gz", usecols=fields)
        d = d[(d.reference == "mean") & (d.conditioning == "spatial") & d.arm.isin(methods)].copy()
        assert len(d) == 360 * len(methods) and (d.status == "ok").all()
        assert (d.sigma_255 == 15).all() and (d.loc[d.arm != "O", "rho"] == 0.5).all()
        assert np.array_equal(d.step, np.where(d.arm == "O", 1, 8))
        d["training_seed"] = d.training_seed.astype(int)
        assert not d.duplicated(keys + ["arm"]).any()
        return d

    original = read_frames(trained, ["O", "S", "P"])
    controls = read_frames(placement, ["O"] + arms)
    combined = pd.concat([original, controls], ignore_index=True)
    assert not combined[fixed].isna().any().any()
    assert (combined.groupby(keys)[fixed].nunique() == 1).all().all()
    # E12 reuses the E11 one-call and aligned outputs. Count each once.
    overlap = combined[combined.arm.isin(["P", "O"])].groupby(keys + ["arm"])
    assert (overlap.size() == 2).all()
    assert (overlap[["prediction_sha256", "q"]].nunique() == 1).all().all()
    data = combined.drop_duplicates(keys + ["arm"])
    q = data.pivot(index=keys, columns="arm", values="q").sort_index()
    assert q.shape == (360, 5) and np.isfinite(q.to_numpy()).all()
    expected = pd.MultiIndex.from_product(
        [sorted(data.parent.unique()), [8, 32], [1, 2, 3], [62026, 62027, 62028]]
    )
    assert q.index.droplevel("case").equals(expected)
    assert data.case.nunique() == 120
    assert (data.groupby("case").training_seed.nunique() == 3).all()

    # The design is balanced. Within each fit, average six images per scene.
    by_fit = q.groupby(level=["parent", "training_seed"]).mean()
    means = by_fit.groupby(level="training_seed").mean()
    print("Within-fit means and percent gain of P over each fit's own baseline")
    for base in ("O", "S"):
        means["gain_vs_" + base] = 100 * (1 - means.P / means[base])
        wins = (by_fit.P - by_fit[base] < -1e-7).unstack()
        print(
            "Number of fits winning per scene vs",
            base,
            wins.sum(axis=1).value_counts().sort_index().to_dict(),
        )
    print(means.to_string(float_format=lambda x: f"{x:.9f}"))

    return by_fit.groupby(level="parent").mean().sort_index()
