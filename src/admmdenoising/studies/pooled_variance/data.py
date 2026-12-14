"""Pure data contracts shared by the Colab renderer and the local verifier."""

import hashlib
import json
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.weights import LUMA
from admmdenoising.paths import source_file

ROOT = Path("data/renders/v2")
CONFIG = Path("configs/protocols/pooled_variance.json")
REPORT = Path("results/records/pooled_variance")
ART = Path("artifacts/training/followups/E05/e05-20261211-v2")
SPLITS = ("train-v2", "dev-v2", "audit-v2", "test-v2")
INPUTS = [(s, r) for s in (8, 32) for r in (1, 2, 3)]
DRIVERS = ("e05_scenes.py", "e05_data.py", "e05_render.py", "experiment_data.py", "weights.py")


def canonical(obj):
    """Hash a stable serialization so dictionary insertion order cannot change identity."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sources():
    """Fingerprint the local drivers used to generate and check the dataset."""
    return {n: sha256(source_file(n)) for n in DRIVERS}


def immutable(path, obj):
    """Permit a repeat write only when it agrees with the existing record."""
    if path.exists():
        if canonical(read_json(path)) != canonical(obj):
            raise ValueError(f"Existing metadata differs at {path}")
    else:
        write_json(path, obj)
    return sha256(path)


def filename(s, r):
    """Name a noisy observation or independent reference by budget and repeat."""
    return f"input-{s:02d}spp-r{r}.npz" if s else f"reference-{r}.npz"


def seeds(rec, s, r, n=0):
    """Expand the allocated seed range for one input or reference stream."""
    start, count = rec["seeds"][filename(s, r)]
    if s:
        assert count == s
    else:
        assert n in (4096, 8192, 16384) and count == 256
        # Reference renders accumulate 64 samples per seed. Each noisy input instead keeps an
        # individual seed for every ray.
        count = n // 64
    return list(range(start, start + count))


def ref_qa(a, b, raw32):
    """Compare reference disagreement with typical 32-sample error in three regions."""
    assert len(raw32) == 3
    a, b = a.astype(float), b.astype(float)
    t = (a + b) / 2
    lum = t @ LUMA
    data = {}
    for name, mask in (
        ("all", np.ones(lum.shape, bool)),
        ("dim", lum <= np.quantile(lum, 0.25)),
        ("highlight", lum >= np.quantile(lum, 0.99)),
    ):

        def rms(z):
            """Measure RMS over the current region's pixels and color channels."""
            return float(np.sqrt(np.mean(np.square(z[mask]))))

        err = rms(a - b)
        base = float(np.median([rms(y - t) for y in raw32]))
        ratio = err / max(base, 1e-8)
        data[name] = dict(
            ab_rmse=err, median_raw32=base, ratio=ratio, pixels=int(mask.sum()), flag=ratio > 0.25
        )
    return data


def flagged(qa):
    """Request further reference sampling if any region fails the agreement check."""
    return any(x["flag"] for x in qa.values())


def validate_bundle(data, spp):
    """Validate the channel set, array layout and numeric values for this render type."""
    assert set(data) == {"beauty", "depth", "normal", "albedo", "valid"} | (
        {"samples"} if spp else set()
    )
    for k, a in data.items():
        if k == "valid":
            assert a.dtype == np.bool_ and a.shape == (256, 256)
            continue
        shape = ((spp,) if k == "samples" else ()) + (256, 256) + (() if k == "depth" else (3,))
        assert a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), k
        if k != "normal":
            assert a.min() >= 0, (k, a.min())
    if spp:
        assert np.array_equal(data["samples"].mean(0, dtype=float).astype("f"), data["beauty"])
    assert (
        data["albedo"].max() <= 1.0001 and np.linalg.norm(data["normal"], axis=-1).max() <= 1.0001
    )
    valid = data["depth"] > 0
    assert np.array_equal(valid, data["valid"]) and valid.any()
    assert all(not data[k][~valid].any() for k in ("normal", "albedo"))


def check(folder, rec, code):
    """Check the layout recipe, files and sampling records against its manifest."""
    m = read_json(folder / "manifest.json")
    assert m["recipe_sha256"] == canonical(rec) and m["id"] == rec["id"]
    assert m["code"] == code and m["runtime"]["variant"] == "cuda_ad_rgb"
    assert m["runtime"]["mitsuba"] == "3.7.1" and m["runtime"]["drjit"] == "1.2.0"
    assert any(gpu in m["runtime"]["gpu"] for gpu in ("L4", "T4"))
    assert m["integrator"] == rec["integrator"] and m["resolution"] == 256
    n = m["reference_spp"]
    assert n in (4096, 8192, 16384)
    assert [a["spp"] for a in m["qa"]] == [x for x in (4096, 8192, 16384) if x <= n]
    assert all(flagged(t["regions"]) for t in m["qa"][:-1])
    assert n == 16384 or not flagged(m["qa"][-1]["regions"])
    files = {filename(s, r) for s, r in INPUTS + [(0, 1), (0, 2)]}
    assert set(m["files"]) == files and {p.name for p in folder.iterdir()} == files | {
        "manifest.json"
    }
    inputs, refs, valid = [], [], []
    for s, r in INPUTS + [(0, 1), (0, 2)]:
        name = filename(s, r)
        p = folder / name
        spec = m["files"][name]
        assert sha256(p) == spec["sha256"] and p.stat().st_size == spec["bytes"]
        assert spec["seeds"] == seeds(rec, s, r, n) and spec["spp"] == (s or n)
        with np.load(p, allow_pickle=False) as z:
            d = dict(z)
        validate_bundle(d, s)
        valid.append(float(d["valid"].mean()))
        if s == 32:
            inputs.append(d["beauty"])
        if not s:
            refs.append(d["beauty"])
    qa = ref_qa(*refs, inputs)
    for k, item in qa.items():
        for field, v in item.items():
            assert np.isclose(v, m["qa"][-1]["regions"][k][field], atol=1e-11, rtol=1e-8)
    assert (n == 16384 or not flagged(qa)) and not np.array_equal(*refs)
    return dict(
        id=rec["id"],
        family=rec["family"],
        split=rec["split"],
        parent=rec["parent"],
        manifest=f"{rec['split']}/{rec['id']}/manifest.json",
        manifest_sha256=sha256(folder / "manifest.json"),
        files={k: v["sha256"] for k, v in m["files"].items()},
        min_valid_fraction=min(valid),
        reference_spp=n,
        unresolved=flagged(qa),
        integrator=rec["integrator"],
        bytes=sum(p.stat().st_size for p in folder.iterdir()),
        runtime_id=m["runtime"]["endpoint"],
    )


def index(plan, verify=True):
    """Reconcile the dataset index with planned layouts and optional file checks."""
    path = ROOT / "dataset.json"
    original = read_json(path) if path.exists() else {}
    if original:
        assert original["plan_sha256"] == canonical(plan)
    entries = {v["id"]: v for v in original.get("layouts", [])}
    done = {}
    for r in plan["parents"]:
        folder = ROOT / r["split"] / r["id"]
        if folder.exists():
            item = entries.get(r["id"])
            if verify or not item:
                row = check(folder, r, plan["code"])
                assert not item or row == item
            else:
                row = item
                assert sha256(folder / "manifest.json") == row["manifest_sha256"]
            done[r["id"]] = row
    assert set(entries) <= set(done)
    value = dict(version="v2", plan_sha256=canonical(plan), layouts=list(done.values()))
    if value != original:
        write_json(path, value)
    return done


def read_inputs(rec, s, r, entry):
    """Restrict reads to the declared development or audit observation and references."""
    if rec["split"] not in ("dev-v2", "audit-v2") or entry["split"] != rec["split"]:
        raise ValueError("E05 comparisons are restricted to dev-v2 and audit-v2")
    assert (
        rec["id"] == entry["id"]
        and entry["manifest"] == f"{rec['split']}/{rec['id']}/manifest.json"
    )

    def load(n, rep):
        """Check the requested bundle and return its channels or double-precision reference."""
        file = filename(n, rep)
        path = ROOT / rec["split"] / rec["id"] / file
        assert sha256(path) == entry["files"][file]
        with np.load(path, allow_pickle=False) as z:
            return dict(z) if n else z["beauty"].astype(float)

    bundle = load(s, r)
    validate_bundle(bundle, s)
    a, b = load(0, 1), load(0, 2)
    return bundle, {"mean": (a + b) / 2, "A": a, "B": b}
