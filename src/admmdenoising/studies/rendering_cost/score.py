"""Local E07 reference access. Render and method inputs are taken from verified timing exports."""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file
from admmdenoising.studies.pooled_variance.metrics import rms, save_csv

from .blocks import RECEIPTS, check_plan, unpack, verify
from .plan import (
    ART,
    OUT,
    ROOT,
    C,
    digest,
    filename,
    now,
    read_json,
    require,
    sha256,
    write_json,
)

REFS = ("mean", "A", "B")
METRICS = ("rgb_rmse", "q", "dim_rmse", "highlight_rmse")
INTERVALS = (
    "total_s",
    "render_s",
    "copy_s",
    "stats_s",
    "maps_s",
    "weight_s",
    "setup_s",
    "denoiser_s",
    "solver_sync_s",
)


def audit_file(pid, spp, repeat):
    """Restrict file lookup to the authorized audit parents and sample streams."""
    if pid not in C["parents"] or C["split"] != "audit-v2":
        raise ValueError("Outside the ten-scene E07 scope")
    entry = inventory()[pid]
    assert entry["split"] == "audit-v2" and entry["id"] == pid
    name = filename(spp, repeat)
    p = ROOT / "audit-v2" / pid / name
    require(p, entry["files"][name])
    return p


@lru_cache(None)
def inventory():
    """Read the recorded input identities for local scoring."""
    return read_json(OUT / "run.json")["inputs"]


@lru_cache(2)
def references(pid):
    """Build independent targets and a mean target from verified references."""

    def load(i):
        """Check and read one high-sample reference for the current scene."""
        path = audit_file(pid, 0, i)
        with np.load(path, allow_pickle=False) as f:
            x = f["beauty"].astype(float)
            assert x.shape == (256, 256, 3) and np.isfinite(x).all()
            return x

    a, b = load(1), load(2)
    assert not np.array_equal(a, b)
    return {k: target(x) for k, x in (("mean", (a + b) / 2), ("A", a), ("B", b))}


def target(t):
    """Compute the dim and highlight masks for this scoring target."""
    light = t @ LUMA
    return t, light <= np.quantile(light, 0.25), light >= np.quantile(light, 0.99)


def metrics(y, z, ref):
    """Measure linear reconstruction error and regional quality against fixed masks."""
    t, lo, hi = ref
    delta = z - t
    err = delta @ LUMA
    e = rms(delta)
    raw = rms(y - t)
    assert np.isfinite(e) and np.isfinite(raw)
    return dict(
        rgb_rmse=e,
        raw_rgb_rmse=raw,
        q=e / raw if raw else None,
        zero_denominator=(raw == 0),
        dim_rmse=rms(err[lo]),
        highlight_rmse=rms(err[hi]),
        dim_bias=float(err[lo].mean()),
        highlight_bias=float(err[hi].mean()),
        dim_n=int(lo.sum()),
        highlight_n=int(hi.sum()),
    )


def block_values(block, plan, spec):
    """Verify a returned block before joining its retained pixels with local references."""
    name = block["id"]
    pid = block["parent"]
    receipt = read_json(RECEIPTS / (name + ".json"))
    path = ART / "exports" / receipt["remote"]["file"]
    require(path, receipt["remote"]["sha256"])
    checked = verify(path, block)
    assert all(receipt[k] == v for k, v in checked.items())
    d, images = unpack(path)
    entry = inventory()[pid]
    setup = read_json(OUT / "session.json")["setup"]
    hashes = {
        **spec["models"],
        "optix": setup["optix"],
        "oidn": setup["oidn_lib"],
        "bm3d": "BM3D-3.0.9-LC",
        "none": "",
    }
    common = dict(
        run=C["id"],
        block=name,
        dataset="v2",
        split="audit-v2",
        parent=pid,
        layout=pid,
        family=entry["family"],
        resolution=256,
        integrator=entry["integrator"],
        host=plan["session"],
    )
    groups = defaultdict(list)
    trials = []
    traces = []
    for row in d["records"]:
        k, r = row["key"], row["render_repeat"]
        method = spec["methods"][k]
        mode, s = method["mode"], method["spp"]
        draws = plan["seeds"][pid][f"{s}-{r}"][mode]
        ident = dict(**common, key=k, method=method["method"], spp=s, repeat=r, rep=row["rep"])
        trials.append(
            dict(
                **ident,
                mode=mode,
                seeds=" ".join(map(str, draws)),
                **{
                    n: v
                    for n, v in row.items()
                    if n not in ("key", "render_repeat", "rep", "trace")
                },
            )
        )
        traces.extend(dict(**ident, **step) for step in row["trace"])
        groups[k, r].append(row)
    quality = []
    first = []
    replay = []
    ts = references(pid)
    originals = {}
    for (key, r), records in groups.items():
        assert [row["rep"] for row in records] == [1, 2, 3]
        row = records[0]
        m = spec["methods"][key]
        model = m["model"]
        mode, s = m["mode"], m["spp"]
        ids = plan["seeds"][pid][f"{s}-{r}"][mode]
        y, z, once = [images[row[a + "_sha256"]] for a in ("input", "prediction", "first")]
        if mode == "stack" and (s, r) not in originals:
            with np.load(audit_file(pid, s, r), allow_pickle=False) as f:
                originals[s, r] = f["beauty"]
        if mode == "stack":
            old = originals[s, r]
            replay.append(
                dict(
                    **common,
                    key=key,
                    repeat=r,
                    spp=s,
                    e05_file=entry["files"][filename(s, r)],
                    e05_y=digest(old),
                    measured_y=digest(y),
                    exact=bool(np.array_equal(old, y)),
                    rms=rms(y.astype(float) - old),
                    max_abs=float(abs(y - old).max()),
                )
            )
        q25, med, q75 = np.percentile([v["total_s"] for v in records], [25, 50, 75])
        cost = {field: float(np.median([v[field] for v in records])) for field in INTERVALS}
        assert cost["total_s"] == med
        meta = dict(
            **common,
            **m,
            key=key,
            repeat=r,
            seeds=" ".join(map(str, ids)),
            checkpoint=hashes[model],
            training_seed=62026 if model == "1k-spatial" else None,
            reference_spp=entry["reference_spp"],
            A_sha256=entry["files"][filename(0, 1)],
            B_sha256=entry["files"][filename(0, 2)],
            manifest_sha256=entry["manifest_sha256"],
            input_sha256=digest(y),
            guide_sha256=row["guide_sha256"],
            c_sha256=row["c_sha256"],
            w_sha256=row["w_sha256"],
            w_mean=row["w_mean"],
            first_sha256=digest(once),
            prediction=path.as_posix(),
            archive_sha256=receipt["remote"]["sha256"],
            prediction_sha256=digest(z),
            status="verified",
            guide_acquisition=row["guide_sha256"] is not None,
        )
        for ref, detail in ts.items():
            quality.append(
                dict(
                    **meta,
                    reference=ref,
                    **metrics(y, z, detail),
                    **cost,
                    time_p25_s=float(q25),
                    time_p75_s=float(q75),
                )
            )
            if m["step"] > 1:
                first.append(
                    dict(
                        **common,
                        source=key,
                        key=f"{model}/first@{s}",
                        model=model,
                        spp=s,
                        repeat=r,
                        mode=mode,
                        reference=ref,
                        input_sha256=digest(y),
                        prediction_sha256=digest(once),
                        prediction=path.as_posix(),
                        **metrics(y, once, detail),
                    )
                )
    return dict(
        quality=quality,
        first=first,
        traces=traces,
        timings=trials,
        replay=replay,
        resource=[
            dict(
                **common,
                begin=d["begin"],
                started=d["started"],
                finished=d["post"]["utc"],
                duration_s=d["duration"],
                cold_scene_s=d["scene_cold_s"],
                cold_backend=json.dumps(d["hardware"]["cold"]),
                process_peak_kib=d["post"]["rss_peak_kib"],
                torch_peak_bytes=d["post"]["torch_peak_bytes"],
                gpu_before=d["pre"]["gpu"],
                gpu_after=d["post"]["gpu"],
                export_s=receipt["export_s"],
                archive_sha256=receipt["remote"]["sha256"],
                bytes=receipt["remote"]["bytes"],
            )
        ],
        warmup=[dict(**common, **w) for w in d["warmups"]],
    )


def cache(path, block, plan, spec):
    """Reuse a scored block only when its input fingerprints still agree."""
    # The score depends on the implementation as well as the archive. A valid result checksum alone
    # cannot establish that it belongs to this run.
    fingerprint = {
        f: sha256(source_file(f))
        for f in ("e07_score.py", "e07_blocks.py", "e05_metrics.py", "weights.py")
    }
    fingerprint.update(
        plan=sha256(OUT / "execution-plan.json"), receipt=sha256(RECEIPTS / (block["id"] + ".json"))
    )
    if (
        path.exists()
        and path.with_suffix(".hash").exists()
        and sha256(path) == path.with_suffix(".hash").read_text()
    ):
        data = read_json(path)
        if data["source"] == fingerprint:
            return data["result"]
    result = block_values(block, plan, spec)
    write_json(path, dict(result=result, source=fingerprint))
    path.with_suffix(".hash").write_text(sha256(path))
    return result


def collect(publish=False):
    """Combine completed blocks and optionally publish the full measurement tables."""
    _, plan, spec = check_plan()
    completed = []
    combined = defaultdict(list)
    for b in spec["blocks"]:
        name = b["id"]
        if not (RECEIPTS / (name + ".json")).exists():
            continue
        p = ART / "scores" / (name + ".json")
        fresh = not p.exists()
        result = cache(p, b, plan, spec)
        if fresh:
            print("Rescored", name, len(result["quality"]), "rows", flush=True)
        completed.append(name)
        for k, v in result.items():
            combined[k].extend(v)
    if not completed:
        return combined
    q = combined["quality"]
    seen = {(a["parent"], a["repeat"], a["key"], a["reference"]): a for a in q}
    assert len(seen) == len(q) == len(combined["timings"])
    assert not any(a["zero_denominator"] for a in q)
    first = {}
    same = 0
    for row in combined["first"]:
        k = (row["parent"], row["repeat"], row["key"], row["reference"])
        if k in first:
            assert first[k]["input_sha256"] == row["input_sha256"]
            assert abs(first[k]["rgb_rmse"] - row["rgb_rmse"]) <= C["tolerances"]["first_rms"]
            same += 1
        else:
            first[k] = row
    combined["first"] = list(first.values())
    for row in q:
        pid, r, k, ref = row["parent"], row["repeat"], row["key"], row["reference"]
        if row["mode"] == "native":
            base = seen.get((pid, r, f"raw@{row['spp']}", ref))
            assert base is not None and row["input_sha256"] == base["input_sha256"], (pid, k, r)
        if row["step"] > 1 and row["model"] in ("1k-spatial", "optix"):
            direct = seen[pid, r, f"{row['model']}/single@{row['spp']}", ref]
            assert row["input_sha256"] == direct["input_sha256"]
            assert row["guide_sha256"] == direct["guide_sha256"]
            assert row["c_sha256"] == direct["c_sha256"]
            first_row = first[pid, r, f"{row['model']}/first@{row['spp']}", ref]
            assert abs(direct["rgb_rmse"] - first_row["rgb_rmse"]) <= C["tolerances"]["first_rms"]
    missed = [b["id"] for b in spec["blocks"] if b["id"] not in completed]
    count = dict(
        blocks=len(completed),
        outputs=len(q) // 3,
        quality=len(q),
        timed=len(combined["timings"]),
        warmups=len(combined["warmup"]),
        traces=len(combined["traces"]),
        first=len(first),
        duplicate_control_checks=same,
        missing=missed,
        exact_stacks=sum(x["exact"] for x in combined["replay"]),
        stack_checks=len(combined["replay"]),
        max_stack_rms=max((x["rms"] for x in combined["replay"]), default=None),
    )
    print({k: v for k, v in count.items() if k != "missing"}, flush=True)
    if publish:
        for kind, filename0 in dict(
            quality="per-case",
            first="matched-first",
            traces="traces",
            timings="timings",
            resource="resources",
            replay="low-spp-replay",
            warmup="warmups",
        ).items():
            if combined[kind]:
                save_csv(OUT / (filename0 + ".csv"), combined[kind])
        write_json(OUT / "score-coverage.json", count)
    return combined


if __name__ == "__main__":
    collect()
