"""Fresh process replay without entering any timing field or relying on the worker solver."""

from contextlib import ExitStack

import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.denoiser_transfer.adapters import RGBFilter

from .cpu_engine import Machine, quiet_gate
from .cpu_export import RECEIPTS, receipt, unpack
from .cpu_forecast import locked
from .cpu_plan import ART, OUT, TOL, clock_state, digest, now, read_json, sha256, write_json


def rms(x):
    """Accumulate squared replay discrepancies in double precision."""
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def reconstruct(engine, sc, m, ids):
    """Deliberately materialize the sample stack and recompute W outside timing."""
    from admmdenoising.models.ffdnet import FFDNetDenoiser, HDRTransform

    draws = []
    for seed in ids:
        v = engine.mi.render(sc, seed=seed, spp=m["spp"] // len(ids))
        engine.dr.eval(v)
        engine.dr.sync_thread()
        draws.append(np.asarray(v, dtype="f").copy())
    stack = np.stack(draws)
    obs = stack.mean(axis=0, dtype="d").astype("f")
    y = obs[..., :3].copy()
    if m["guides"]:
        guide = obs[..., 3:].copy()
        guide[guide[..., 6] <= 0, :6] = 0
    else:
        guide = None
    w = None
    if m["step"] > 1:
        if m["solver"] == "scalar":
            w = np.full(y.shape[:2], m["rho"], "f")
        else:
            rays = stack[..., :3] @ LUMA
            ratio = rays.max(axis=0) / np.maximum(rays.sum(axis=0, dtype="d"), 0.01 * m["spp"])
            # Subtract the equal-share contribution before scaling dominance. A pixel with
            # identical rays contributes no evidence of an outlier.
            v = np.maximum(0.0, ratio - 1 / m["spp"])
            top = np.percentile(v[v > 0], 90) if np.any(v > 0) else 1.0
            score = (v / top).clip(0, 1)
            w = np.float32(m["rho"] * (1.0 + m["alpha"] * (score - score.mean())))
    if not m["step"]:
        return y, y, y, guide, w, []
    with ExitStack() as handles:
        if m["model"] == "frozen":
            denoise = FFDNetDenoiser(engine.net, HDRTransform(knee=0.12, white=4.0), 10 / 255)
        elif m["model"] == "oidn":
            denoise = handles.enter_context(engine.dev.filter(guide[..., :3], guide[..., 3:6]))
        else:
            denoise = handles.enter_context(RGBFilter(engine.dev, y.shape))
        z = x = y
        u = np.zeros_like(y)
        checks = []
        for step in range(m["step"]):
            # Exact first primal equality as in E06. Remaining updates evaluated independently.
            old_z, old_x, old_u = z, x, u
            if step:
                x = (y + w[..., None] * (old_z - u)) / (1.0 + w[..., None])
            z = denoise(x + u)
            if step == 0:
                first = z.copy()
            if w is not None:
                u = old_u + (x - z)
            checks.append(
                dict(
                    primal_rms=rms(x - z),
                    dual_rms=None if w is None else rms((z.astype("d") - old_z) * w[..., None]),
                    u_change_rms=rms(u.astype("d") - old_u),
                    x_change_rms=rms(x.astype("d") - old_x),
                    z_change_rms=rms(z.astype("d") - old_z),
                )
            )
    return y, z, first, guide, w, checks


def run():
    """Repeat selected accepted measurements without timing and check the saved pixels."""
    h, plan = locked()
    quiet_gate("independent replay", 5)
    if clock_state()["stop_measurements_remaining_s"] < 40:
        raise TimeoutError("Protected closeout")
    machine = Machine()
    blocks = [b for b in plan["blocks"] if (RECEIPTS / (b["id"] + ".json")).exists()]
    required = set(
        k
        for b in blocks
        for k, m in plan["methods"].items()
        if m["tier"] <= read_json(RECEIPTS / (b["id"] + ".json"))["level"]
    )
    rows = []
    for b in sorted(
        blocks, key=lambda z: (z["parent"] != "diffuse-maze-end", z["repeat"] != 1, z["id"])
    ):
        if not required:
            break
        r = receipt(b, h)
        chosen = {k for k in required if plan["methods"][k]["tier"] <= r["level"]}
        if not chosen:
            continue
        from pathlib import Path

        data, arr = unpack(Path(r["path"]))
        scenes, _ = machine.scenes(b["parent"])
        for key in sorted(chosen):
            m = plan["methods"][key]
            record = next(v for v in data["timings"] if v["key"] == key and v["rep"] == 1)
            ids = plan["draws"][f"{b['parent']}/{b['repeat']}/{m['spp']}/{m['mode']}"]
            y, z, first, guide, w, steps = reconstruct(machine, scenes[m["guides"]], m, ids)
            check = dict(key=key, parent=b["parent"], repeat=b["repeat"], steps=len(steps))
            for name, x in (
                ("input", y),
                ("prediction", z),
                ("first", first),
                ("guide", guide),
                ("w", w),
            ):
                ref = record[name + "_sha256"]
                if x is None:
                    assert not ref
                    continue
                diff = rms(x.astype("d") - arr[ref])
                check[name + "_rms"] = diff
                check[name + "_exact"] = ref == digest(x)
                assert diff <= TOL["repeat_rms"], check
            old = [x for x in data["traces"] if x["key"] == key and x["rep"] == 1]
            assert len(steps) == len(old) == m["step"]
            maxdev = max(
                (
                    abs(v - saved[k])
                    for saved, diag in zip(old, steps, strict=True)
                    for k, v in diag.items()
                    if v is not None
                ),
                default=0.0,
            )
            assert maxdev <= TOL["repeat_rms"], (key, maxdev)
            check["max_trace_error"] = maxdev
            rows.append(check)
            required.remove(key)
    machine.close()
    assert not required
    write_json(
        OUT / "replay.json",
        dict(
            lock=h,
            hardware=machine.properties,
            source=sha256(source_file("e07cpu_replay.py")),
            observations=rows,
            finish=clock_state(),
            exact=sum(x["prediction_exact"] for x in rows),
        ),
    )
    print(
        "Replayed", len(rows), "settings,", sum(x["prediction_exact"] for x in rows), "exact", now()
    )


if __name__ == "__main__":
    run()
