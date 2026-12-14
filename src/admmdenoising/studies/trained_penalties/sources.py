"""E11 only. Read archived predictions through their original receipt chains."""

import hashlib
import importlib.metadata as md
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as old
from admmdenoising.studies.held_out_test.data import (
    E09_RECORDS,
    TEST,
    V5,
    check,
    checked,
    digest,
    git,
    hashes,
    now,
    read,
    rows,
    sha256,
    write,
)

CONFIG = Path("configs/protocols/trained_penalties.json")
C = read(CONFIG)
SEEDS, REFS = C["training_seeds"], C["references"]
NEW, OLD = C["new"], C["archived"]
BASE = Path("report/followups/E11")
LOCAL = Path("artifacts/training/followups/E11")
DEV = E09_RECORDS.parent / "e09s-20261212"
T = old.REP / TEST
ROADMAP = Path("report/EXPERIMENT_ROADMAP.md")
STAGES = {"O": "trained", "F1": "trained", "Raw": "core", "OIDN": "core", "OptiX": "optix"}
SOURCES = [CONFIG, source_file("e11_sources.py"), source_file("e11.py")]


def path(run):
    """Validate the timestamped run ID before deriving its output folder."""
    if not re.fullmatch(r"e11-\d{8}-\d{6}", run):
        raise ValueError(run)
    return BASE / run


def hash_bytes(b):
    """Hash the original bytes of a source record."""
    return hashlib.sha256(b).hexdigest()


def rules():
    """Capture the protocol passages controlling this follow-up."""
    s = ROADMAP.read_text(encoding="utf8")

    def section(start, end):
        """Hash one bounded passage independently of unrelated roadmap changes."""
        a = s.index(f'<a id="{start}"></a>')
        b = s.index(end, a)
        return hash_bytes(s[a:b].strip().encode())

    return {
        "final-protocol": section("final-protocol", '<a id="transfer-rules">'),
        "e11": section("e11", '<a id="e12">'),
        "final-closeout": section("final-closeout", "### Final results log"),
    }


def history():
    """Check previous seals against the original text, without rolling back the roadmap."""
    check(old.REP / "closeout.json", C["e10_closeout"])
    h = read(old.REP / "closeout.json")["sha256"]
    b = subprocess.check_output(["git", "show", "4905153:" + ROADMAP.as_posix()])
    assert hash_bytes(b) == h.pop(ROADMAP.as_posix()) == C["e10_roadmap_4905153"]
    checked(h)
    assert old.locked() == C["e10_lock"]
    plan = read(old.PLAN)
    checked(plan["assets"])
    v = read(T / "verification.json")
    assert v["passed"] and v["lock"] == C["e10_lock"] and v["split"] == TEST
    checked(v["artifacts"])
    cov = read(T / "coverage.json")
    assert cov["verified"] == cov["expected"] == v["images"] == 4560
    assert cov["cases"] == 120 and cov["parents"] == 20 and cov["failed"] == cov["missing"] == 0
    check(DEV / "closeout.json", C["e09s_closeout"])
    d = read(DEV / "closeout.json")
    assert len(checked(d["hashes"])) == 115
    for p, expected in d["documentation"]["sections"].items():
        historic = Path(p) == ROADMAP
        text = (
            subprocess.check_output(["git", "show", "f1a2338:" + p]).decode("utf8")
            if historic
            else Path(p).read_text(encoding="utf8")
        )
        blocks = re.findall(r"<!-- E09S BEGIN -->(.*?)<!-- E09S END -->", text, re.S)
        assert blocks and (not historic or len(blocks) == 6)
        assert hash_bytes("\n".join(blocks).encode()) == expected
    assert read(DEV / "inference.json")["policy"]["tolerance"] == C["tolerance"]
    return dict(
        e10_files=len(h),
        roadmap_4905153=hash_bytes(b),
        test_files=len(v["artifacts"]),
        assets=len(plan["assets"]),
        frozen=len(plan["frozen_files"]),
        e09s_files=115,
        e09s_sections_f1a2338=d["documentation"]["sections"],
        pins=hashes(
            [
                old.RUNFILE,
                old.PLAN,
                old.REP / "method-registry.json",
                E09_RECORDS / "model-registry.json",
                T / "verification.json",
                T / "per-case.csv.gz",
                T / "summary.csv",
                T / "coverage.json",
                DEV / "analysis/method-means.csv.gz",
                *[T / (s + "-complete.json") for s in set(STAGES.values())],
            ]
        ),
    )


def cases():
    """Reconcile the render inventory with the previously evaluated cases."""
    check(V5 / "inventory.csv", C["inventory"])
    inventory = {v["id"]: v for v in rows(V5 / "inventory.csv")}
    all_cases = old.metadata()  # verifies manifests, distinct geometry and 22,960 disjoint seeds
    assert len(inventory) == 90 and all_cases == old.run()["cases"]
    for e in all_cases:
        assert all(
            str(e[k]) == inventory[e["parent"]][k]
            for k in ("parent", "split", "family", "manifest_sha256", "reference_spp")
        )
    group = old.Reader(TEST).cases
    assert TEST == C["split"] and group == sorted(group, key=lambda e: e["case"])
    parents = {e["parent"] for e in group}
    assert len(parents) == 20 and not parents.intersection(
        e["parent"] for e in all_cases if e["split"] != TEST
    )
    assert {e["case"] for e in group} == {
        f"{p}/{s:02d}spp-r{r}" for p in parents for s in (8, 32) for r in (1, 2, 3)
    }
    assert Counter(e["family"] for e in group).most_common()[0][1] == 12
    assert all(e["reference_spp"] == 4096 and e["resolution"] == 256 for e in group)
    return group


def models():
    """Identify the mixed-training checkpoints for each matched seed."""
    reg = read(E09_RECORDS / "model-registry.json")
    check(E09_RECORDS / "checkpoint-index.json", reg["checkpoint_index"])
    fits = {}
    for seed in SEEDS:
        pair = {
            m["conditioning"]: m
            for m in reg["models"]
            if m["training_seed"] == seed and m["distribution"] == "mixed"
        }
        a, b = pair["spatial"], pair["uniform"]
        assert all(a[k] == v for k, v in C["model"].items())
        assert a["id"] == f"mixed-{seed}-spatial" and a["status"] == "verified"
        assert a["model_sha256"] != b["model_sha256"] and a["checkpoint"] == b["checkpoint"]
        assert a["draw_sha256"] == b["draw_sha256"] and a["checkpoint"].endswith(
            f"/mixed-{seed}-1000.pt"
        )
        check(a["checkpoint"], a["checkpoint_sha256"])
        check(E09_RECORDS / "corpus.json", a["corpus_sha256"])
        fits[str(seed)] = a
    assert len({m["model_sha256"] for m in fits.values()}) == 3
    return fits


def registry(fits):
    """Link new comparison roles to the previously registered physical methods."""
    methods = read(old.REP / "method-registry.json")
    assert methods == read(old.PLAN)["methods"]
    out = {}
    for arm, group in OLD.items():
        for m in methods:
            if m["group"] != group:
                continue
            seed = m["training_seed"]
            assert not m["uses_reference"]
            if arm in ("O", "F1"):
                fit = fits[str(seed)]
                assert m["model"] == fit["id"] and m["conditioning"] == "spatial"
                assert (
                    m["model_sha256"] == fit["model_sha256"]
                    and m["checkpoint"] == fit["checkpoint_sha256"]
                )
                assert (m["backend"], m["sigma_255"], m["alpha_C"]) == ("PyTorch CPU FP32", 15, 0.9)
                assert (m["solver"], m["step"], m["rho"], m["alpha"]) == (
                    ("single", 1, None, None) if arm == "O" else ("firefly", 8, 1.0, 0.9)
                )
            else:
                assert seed is None and (arm == "Raw" or m["guides"] == "albedo+normal")
            out[key(arm, seed)] = dict(m, arm=arm)
    assert len(out) == 9
    for seed in SEEDS:
        for arm, solver in NEW.items():
            m = out[key("F1", seed)].copy()
            label = f"mixed-spatial/{solver}@0.5"
            method = f"mixed-{seed}-spatial/{solver}@0.5"
            m.update(
                arm=arm,
                method=method,
                trajectory_id=method,
                solver=solver,
                group=label,
                alias=label,
                rho=0.5,
                alpha=C["alpha_W"][arm],
                source="RGB+samples+geometry" if arm == "P" else "RGB+samples",
            )
            out[key(arm, seed)] = m
    assert len(out) == 18 and len({a["method"] for a in out.values()}) == 18
    return out


def key(arm, seed):
    """Include the fit in the array name only for trained methods."""
    return f"{seed}-{arm}" if seed else arm


def validate_rgb(z, trained=True):
    """Check linear frame shape, dtype and any trained-output range restrictions."""
    assert z.dtype == np.float32 and z.shape == (256, 256, 3) and np.isfinite(z).all()
    # Only the trained model uses the bounded HDR transform. Raw and native guided outputs can
    # legitimately exceed its white point.
    if trained:
        assert z.min() >= 0 and z.max() <= 4.00001


def validate_trace(trace):
    """Require eight ordered updates and valid fractions for all clipping diagnostics."""
    assert [r["step"] for r in trace] == list(range(1, 9))
    for r in trace:
        assert all(0 <= r[f] <= 1 for f in ("negative", "above_white", "clipped"))
        assert all(
            np.isfinite(r[f]) and r[f] >= 0
            for f in (
                "primal_rms",
                "dual_rms",
                "x_change_rms",
                "z_change_rms",
                "u_change_rms",
                "denoiser_seconds",
                "solver_seconds",
            )
        )


def ledger(entries, methods):
    """Index historical score rows and reconcile their method summaries."""
    index = {e["case"]: {} for e in entries}
    by = {e["case"]: e for e in entries}
    aliases = {v: k for k, v in OLD.items()}
    for r in rows(T / "per-case.csv.gz"):
        if r["group"] not in aliases:
            continue
        arm = aliases[r["group"]]
        case, ref = r["case"], r["reference"]
        k = key(arm, r["training_seed"])
        m = methods[k]
        assert ref in REFS and m["arm"] == arm and r["status"] == "ok" and r["run"] == old.RUN
        assert all(r[f] == str(v) for f, v in by[case].items())
        assert all(r[f] == ("" if v is None else str(v)) for f, v in m.items() if f != "arm"), (
            case,
            k,
        )
        assert r["prediction"] == (old.ART / TEST / STAGES[arm] / case / "linear.npz").as_posix()
        assert r["array"] == r["method"] and r["target_sha256"] and r["prediction_sha256"]
        group = index[case].setdefault(k, {})
        assert ref not in group
        group[ref] = r
    assert all(len(d) == 9 and all(set(v) == set(REFS) for v in d.values()) for d in index.values())
    for arm, q in (("O", 0.53570), ("F1", 0.52086)):
        avg = np.mean([float(d[key(arm, s)]["mean"]["q"]) for d in index.values() for s in SEEDS])
        (row,) = [
            r
            for r in rows(T / "summary.csv")
            if (r["group"], r["spp"], r["training_seed"], r["reference"])
            == (OLD[arm], "both", "all", "mean")
        ]
        assert abs(avg - float(row["q"])) < 1e-12 and abs(avg - q) < 0.000005
    return index


def sources(entries, methods, index):
    """Check the source receipts and prediction records for every reused observation."""
    specs = {}
    for stage in sorted(set(STAGES.values())):
        complete = read(T / (stage + "-complete.json"))
        assert len(complete["receipts"]) == 120
        check(T / (stage + "-plan.json"), complete["plan"])
        for e in entries:
            case = e["case"]
            p = old.ART / TEST / stage / case / "receipt.json"
            rh = check(p, complete["receipts"][case])
            rec = read(p)
            assert rec["case"] == e and rec["plan"] == complete["plan"] and rec["stage"] == stage
            for k, rr in index[case].items():
                m = methods[k]
                if STAGES[m["arm"]] != stage:
                    continue
                a = rec["predictions"][m["method"]]
                assert a["input_digest"] == rec["inputs"]["beauty"]
                for r in rr.values():
                    assert r["archive_sha256"] == rec["sha256"]
                    assert all(
                        r[f] == ("" if v is None else str(v)) for f, v in a.items() if f != "trace"
                    ), (case, k)
                if m["arm"] == "O":
                    assert len(a["trace"]) == 1 and a["trace"][0]["step"] == 1
                if m["arm"] == "F1":
                    validate_trace(a["trace"])
            specs.setdefault(case, {})[stage] = dict(
                receipt=rh, archive=rec["sha256"], path=p.as_posix()
            )
    return specs


def originals(manifest, e, bundle, conditioning, fire1):
    """Read only the nine required arrays. HDR raw and guided controls are uncapped."""
    images, meta = {}, {}
    inputs = {
        k: digest(bundle[k]) for k in ("albedo", "beauty", "depth", "normal", "samples", "valid")
    }
    for stage, spec in manifest["sources"][e["case"]].items():
        p = Path(spec["path"])
        check(p, spec["receipt"])
        rec = read(p)
        assert rec["case"] == e and rec["inputs"] == inputs and rec["sha256"] == spec["archive"]
        archive = p.with_name("linear.npz")
        check(archive, spec["archive"])
        with np.load(archive, allow_pickle=False) as z:
            assert len(z.files) == len(set(z.files)) and set(z.files) == set(rec["predictions"])
            for k, m in manifest["methods"].items():
                arm, a = m["arm"], m["method"]
                if STAGES.get(arm) != stage:
                    continue
                r = rec["predictions"][a]
                v = z[a]
                validate_rgb(v, stage == "trained")
                assert digest(v) == r["prediction_sha256"] and r["input_digest"] == inputs["beauty"]
                if stage == "trained":
                    assert r["c_sha256"] == digest(conditioning)
                    if arm == "F1":
                        assert r["w_sha256"] == digest(fire1)
                elif arm == "Raw":
                    assert np.array_equal(v, bundle["beauty"])
                else:
                    assert r["guide_digest"] == inputs["normal"] + ":" + inputs["albedo"]
                images[k] = v
                meta[k] = dict(
                    r,
                    arm=arm,
                    prediction=archive.as_posix(),
                    array=a,
                    archive_sha256=spec["archive"],
                    receipt=p.as_posix(),
                    receipt_sha256=spec["receipt"],
                )
    assert len(images) == 9
    return images, meta


def freeze(run, start):
    """Freeze the protocol, models and archived inputs under a new run ID."""
    out = path(run)
    assert not (out / "run.json").exists()
    assert (C["rho"], C["step"], SEEDS, REFS) == (0.5, 8, [62026, 62027, 62028], ["mean", "A", "B"])
    assert NEW == {"S": "scalar", "F": "firefly", "P": "pooled"} and C["alpha_W"] == {
        "S": 0,
        "F": 0.9,
        "P": 0.9,
    }
    assert C["workers"] == 2 and C["torch_intra"] == 4 and C["torch_inter"] == 1
    provenance = history()
    entries, fits = cases(), models()
    methods = registry(fits)
    index = ledger(entries, methods)
    specs = sources(entries, methods, index)
    v = dict(
        run=run,
        start_utc=start,
        freeze_utc=now(),
        config=C,
        protocol=rules(),
        cases=entries,
        models=fits,
        methods=methods,
        sources=specs,
        provenance=provenance,
        command=sys.orig_argv,
        revision=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        dirty=git(
            "status", "--short", "--untracked-files=all", "--", *[str(p) for p in SOURCES]
        ).splitlines(),
        dirty_source_hashes=hashes(SOURCES),
        python=sys.version,
        machine=platform.platform(),
        cpu=platform.processor(),
        packages={
            n: md.version(n)
            for n in ("numpy", "torch", "scipy", "matplotlib", "opencv-python", "Pillow")
        },
        precision="PyTorch CPU FP32 channels last, eval, inference mode, deterministic",
        stages="Freeze inference here. Pin analysis and verification sources separately at export.",
        split_checks=dict(distinct_geometry=90, disjoint_draws=22960, training=40, test=20),
        archive_q={
            k: float(
                np.mean([float(d[key(k, s)]["mean"]["q"]) for d in index.values() for s in SEEDS])
            )
            for k in ("O", "F1")
        },
    )
    h = write(out / "run.json", v)
    write(out / "run-sha256.json", {"run.json": h})
    print("Frozen", run, h, v["archive_q"], flush=True)
    return h


def load(run):
    """Reject configuration or protocol drift before returning the verified manifest."""
    out = path(run)
    h = check(out / "run.json", read(out / "run-sha256.json")["run.json"])
    v = read(out / "run.json")
    assert v["run"] == run and v["config"] == C and rules() == v["protocol"]
    assert hashes(SOURCES) == v["dirty_source_hashes"]
    assert v["packages"] == {k: md.version(k) for k in v["packages"]}
    checked(v["provenance"]["pins"])
    assert old.locked() == C["e10_lock"]
    return h, v
