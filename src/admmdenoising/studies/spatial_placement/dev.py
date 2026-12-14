"""Dev-only source joins. Neither test results nor audit images are inputs to this module."""

import hashlib
import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from admmdenoising.paths import source_file
from admmdenoising.studies.intermediate_training.data import (
    ART,
    REPORT,
    ROOT,
    V5,
    canonical,
    check,
    digest,
    entries,
    git,
    immutable,
    load,
    now,
    read_json,
    read_rows,
    sha256,
    targets,
    verify,
)
from admmdenoising.studies.intermediate_training.eval import read_case
from admmdenoising.studies.pooled_variance.data import filename, seeds

from .design import (
    CFG,
    CONFIG,
    DEV,
    GROUPS,
    ID,
    OUT,
    REFS,
    ROAD,
    ROLES,
    SEEDS,
    TEST,
    check_roles,
    checked_run,
    comparisons,
    hashes,
    progress,
    protocol,
    verify_files,
)

SUP = REPORT.parent / "e09s-20261212"
PREV = ART.parent / SUP.name
REG = REPORT / "model-registry.json"
SOLVER = {"single": "O", "scalar": "S", "firefly": "F", "pooled": "P"}


def documentation():
    """Verify the protocol passages inherited from the training supplement."""
    expected = read_json(SUP / "closeout.json")["documentation"]["sections"]
    verified = {}
    for name, h in expected.items():
        hist = name == ROAD.as_posix()
        content = (
            subprocess.check_output(["git", "show", "f1a2338:" + name]).decode("utf8")
            if hist
            else Path(name).read_text(encoding="utf8")
        )
        blocks = re.findall(
            r"<!-- E09S BEGIN -->(.*?)<!-- E09S END -->", content.replace("\r\n", "\n"), re.S
        )
        val = hashlib.sha256("\n".join(blocks).encode("utf8")).hexdigest()
        check(
            val == h
            and (
                not hist
                or (
                    len(blocks) == 6
                    and h == "de88388f3c927917c2955e93e13e52a4762e67ae4ee95d6d60f80c69a5d1791b"
                )
            ),
            name,
        )
        verified[name] = dict(
            revision="f1a2338" if hist else "current", blocks=len(blocks), sha256=val
        )
    return verified


def membership(rows, split):
    """Check scene, repeat and sampling coverage for the declared split."""
    check(split in ROLES and len(rows) == CFG["expected"][split]["cases"], split)
    verify(V5 / "inventory.csv", CFG["inventory"])
    inventory = {r["id"]: r for r in read_rows(V5 / "inventory.csv") if r["split"] == split}
    plan = {
        r["id"]: r for r in read_json(V5 / "split-seeds.json")["parents"] if r["split"] == split
    }
    check(
        set(inventory) == set(plan) == {r["parent"] for r in rows}
        and len(inventory) == CFG["expected"][split]["parents"],
        "Parent set",
    )
    check(
        [r["case"] for r in rows]
        == [f"{p}/{n:02d}spp-r{i}" for p in sorted(plan) for n in (8, 32) for i in (1, 2, 3)],
        "Case ordering",
    )
    draws = set()
    for parent, rec in plan.items():
        check(Path(parent).name == parent and inventory[parent]["parent"] == parent, parent)
        path = ROOT / split / parent / "manifest.json"
        h = verify(path, inventory[parent]["manifest_sha256"])
        m = read_json(path)
        check(
            m["id"] == parent and canonical(rec) == m["recipe_sha256"] and m["resolution"] == 256,
            parent,
        )
        for n, i in [(n, i) for n in (8, 32) for i in (1, 2, 3)] + [(0, 1), (0, 2)]:
            f = m["files"][filename(n, i)]
            seq = seeds(rec, n, i, 4096)
            check(f["seeds"] == seq and draws.isdisjoint(seq) and len(set(seq)) == len(seq), parent)
            draws.update(seq)
            if n:
                (e,) = [e for e in rows if e["case"] == f"{parent}/{n:02d}spp-r{i}"]
                check(
                    e["split"] == split
                    and e["family"] == inventory[parent]["family"]
                    and e["spp"] == n
                    and e["repeat"] == i
                    and e["manifest_sha256"] == h
                    and e["input_sha256"] == f["sha256"]
                    and (e["first_seed"], e["last_seed"]) == (seq[0], seq[-1])
                    and e["reference_spp"] == 4096
                    and e["ref_a_sha256"] == m["files"][filename(0, 1)]["sha256"]
                    and e["ref_b_sha256"] == m["files"][filename(0, 2)]["sha256"],
                    parent,
                )
    return draws


def audit_sources():
    """Authenticate the earlier development evidence used for cached controls."""
    seal = verify(SUP / "closeout.json", CFG["E09s"])
    files = read_json(SUP / "closeout.json")["hashes"]
    check(len(files) == 115, "E09s seal")
    verify_files(files)
    source = read_json(SUP / "run.json")
    verify_files(source["original"])
    verify_files(source["sources"])
    pre = read_json(SUP / "preflight.json")
    verify(SUP / "run.json", pre["run"])
    checks = read_json(SUP / "0.5/checks.json")
    verify(SUP / "0.5-block.json", checks["block"])
    verify(SUP / "inference.json", checks["stage"])
    for k, h in checks["tables"].items():
        verify(SUP / "0.5" / k, h)
    check(
        checks["predictions"] == checks["unique_keys"] == 2160
        and checks["verified_reference_scores"] == 6480
        and read_json(SUP / "inference.json")["policy"]["tolerance"] == CFG["tolerance"],
        "E09s checks",
    )
    receipts = {}
    for k in ("0.125", "0.5", "0.75", "shuffle"):
        b = read_json(SUP / f"{k}-block.json")
        d = PREV / ("shuffle" if k == "shuffle" else "sweep") / str(b["rho"])
        check(
            b["plan"] == checks["stage"] and len(b["receipts"]) == (180 if k == "shuffle" else 360),
            k,
        )
        for key, h in b["receipts"].items():
            verify(d / key / "receipt.json", h)
        receipts[k] = len(b["receipts"])
    rows = source["entries"]
    check(rows == entries(DEV) and all(e["split"] == DEV for e in rows), "Dev only")
    draws = membership(rows, DEV)
    verify(REG, CFG["registry"])
    models = {m["id"]: m for m in read_json(REG)["models"] if m["distribution"] == "mixed"}
    check(len(models) == 6 and len({m["model_sha256"] for m in models.values()}) == 6, "Models")
    for s in SEEDS:
        for g in GROUPS:
            k = f"mixed-{s}-{g}"
            m = models[k]
            check(
                m == source["models"][k]
                and m["update"] == 1000
                and m["conditioning"] == g
                and m["training_seed"] == s
                and m["alpha_C"] == CFG["alpha_C"][g]
                and m["sigma_255"] == 15
                and [m["knee"], m["white"]] == CFG["hdr"]
                and m["status"] == "verified",
                k,
            )
            verify(Path(m["checkpoint"]), m["checkpoint_sha256"])
    return (
        rows,
        models,
        dict(
            E09s=seal,
            hashes_verified=len(files),
            historical=documentation(),
            receipts_verified=receipts,
            supplement=pre["run"],
            registry=sha256(REG),
            checks=sha256(SUP / "0.5/checks.json"),
            ledgers=hashes(
                [
                    SUP / "controls.csv.gz",
                    SUP / "0.5/per-case.csv.gz",
                    V5 / "inventory.csv",
                    V5 / "split-seeds.json",
                    SUP / "placement/effects.csv",
                ]
            ),
            unique_dev_draws=len(draws),
        ),
    )


def plan():
    """Record the development inventory and split-specific roles before execution."""
    stats = progress("E12 initialization")
    check_roles(ROLES[TEST], comparisons(TEST))
    rows, models, provenance = audit_sources()
    if (OUT / "run.json").exists():
        r = checked_run()
        check(
            r["provenance"] == provenance and r["entries"] == rows and r["models"] == models,
            "Changed inputs",
        )
        return r
    sources = hashes(
        [
            CONFIG,
            *[source_file(x + ".py") for x in ("e12_dev", "e12_design", "e12_maps", "e12_cpu")],
            Path("tests/studies/spatial_placement/test_spatial_placement.py"),
        ]
    )
    sources.update(read_json(SUP / "run.json")["sources"])
    run = dict(
        id=ID,
        utc=now(),
        config=CFG,
        protocol=protocol(),
        command=sys.orig_argv,
        revision=git("rev-parse", "HEAD"),
        status=git("status", "--short", "--branch").splitlines(),
        sources=sources,
        provenance=provenance,
        entries=rows,
        models=models,
        methods=ROLES,
        comparisons={s: comparisons(s) for s in ROLES},
        test_order="After transfer lock only. E10 Reader cases sorted by case, then ascending training seed.",
        execution="A then B, development verification, freeze, C. Pin analysis and later source adapters by stage.",
        python=sys.version,
        packages={
            k: version(k)
            for k in ("numpy", "scipy", "torch", "opencv-python", "matplotlib", "Pillow", "psutil")
        },
        hardware=[platform.processor(), platform.platform()],
        threads={
            k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        initial=stats,
    )
    immutable(OUT / "run-sha256.json", {"run": immutable(OUT / "run.json", run)})
    return checked_run()


class Development:
    """Provide verified training-study controls for development observations."""

    def __init__(self, run):
        """Index direct and half-penalty predictions by the development case keys."""
        self.cases = run["entries"]
        self.models = run["models"]
        self.assets = read_json(SUP / "preflight.json")["cases"]
        self.direct = {s: read_json(REPORT / f"mixed-{s}.json") for s in SEEDS}
        self.block = read_json(SUP / "0.5-block.json")
        self.ledger = defaultdict(dict)
        for file in (SUP / "controls.csv.gz", SUP / "0.5/per-case.csv.gz"):
            for r in read_rows(file):
                if r["distribution"] != "mixed" or (file.parent == SUP and r["solver"] != "single"):
                    continue
                k = r["case"], int(r["training_seed"]), r["conditioning"], SOLVER[r["solver"]]
                check(
                    r["split"] == DEV
                    and r["reference"] in REFS
                    and r["reference"] not in self.ledger[k],
                    k,
                )
                self.ledger[k][r["reference"]] = r
        check(
            len(self.ledger) == 1440 and all(len(d) == 3 for d in self.ledger.values()),
            "Dev cache keys",
        )

    def load(self, e):
        """Load only observations on this run's development list."""
        check(e in self.cases and e["split"] == DEV, "Dev allowlist")
        b = load(e, DEV)
        check(digest(b["beauty"]) == self.assets[e["case"]]["raw"], e["case"])
        return b

    def targets(self, e):
        """Read independent scoring references for a permitted development entry."""
        check(e in self.cases and e["split"] == DEV, "Dev references")
        t = targets(e, DEV)
        check(
            {k: digest(v) for k, v in t.items()} == self.assets[e["case"]]["references"],
            "Target mismatch",
        )
        return t

    def cached(self, e, seed, parity=False):
        """Check prior receipts and recover predictions for one paired training seed."""
        from admmdenoising.studies.intermediate_training.sweep_cpu import directory, read_job

        check(e in self.cases and seed in SEEDS, "Dev cache allowlist")
        tag = f"mixed-{seed}"
        case = e["case"]
        ledger = self.direct[seed]
        d = ART / "development" / tag / case
        old = verify(d / "receipt.json", ledger["receipts"][case])
        orig, images, _ = read_case(tag, e, ledger["inference"], ledger["checkpoint"], arrays=True)
        dest = directory(e, tag, 0.5, False)
        signed = verify(dest / "receipt.json", self.block["receipts"][case + "/" + tag])
        _, rec, loops = read_job(e, tag, 0.5, False, self.block["plan"])
        # Direct calls and iterative outputs come from different archives. Pair them only when they
        # share the checkpoint and all scoring targets.
        t = self.assets[case]["references"]
        check(
            orig["target_sha256"] == rec["target_sha256"] == t
            and rec["checkpoint"] == ledger["checkpoint"],
            case,
        )
        result = {}
        for g in GROUPS:
            model = self.models[tag + "-" + g]
            for solver, k in SOLVER.items():
                direct = k == "O"
                key = g + "-" + solver
                meta = orig["predictions"][key] if direct else rec["meta"][key]
                path = d / "predictions.npz" if direct else dest / "linear.npz"
                z = (images if direct else loops)[key]
                h = (orig if direct else rec)["archive_sha256"]
                rows = self.ledger[case, seed, g, k]
                for ref, r in rows.items():
                    check(
                        r["prediction"] == path.as_posix()
                        and r["array"] == key
                        and r["status"] == "ok"
                        and r["prediction_sha256"] == meta["prediction_sha256"]
                        and r["archive_sha256"] == h
                        and r["model_sha256"] == model["model_sha256"]
                        and r["input_digest"] == meta["input_digest"]
                        and r["checkpoint"] == ledger["checkpoint"] == model["checkpoint_sha256"]
                        and r["c_sha256"] == meta["c_sha256"]
                        and r["w_sha256"] == (meta["w_sha256"] or "")
                        and all(
                            r[n] == e[n]
                            for n in (
                                "input_sha256",
                                "ref_a_sha256",
                                "ref_b_sha256",
                                "manifest_sha256",
                            )
                        )
                        and r["rho"] == ("" if direct else "0.5")
                        and int(r["step"]) == (1 if direct else 8)
                        and int(r["sigma_255"]) == 15
                        and (direct or r["target_sha256"] == t[ref]),
                        (case, key, ref),
                    )
                result[g, k] = (
                    z,
                    dict(
                        source=rows["mean"]["run"],
                        prediction=path.as_posix(),
                        array=key,
                        archive_sha256=h,
                        receipt_sha256=old if direct else signed,
                        trace=meta["trace"],
                        c_sha256=meta["c_sha256"],
                        input_digest=meta["input_digest"],
                        w_sha256=meta["w_sha256"],
                        prediction_sha256=meta["prediction_sha256"],
                        direct_sha256=digest(images[g + "-single"]),
                        model_sha256=model["model_sha256"],
                        target_hashes=t,
                    ),
                )
                if not direct:
                    check(meta["direct_sha256"] == result[g, k][1]["direct_sha256"], "Dev O")
        return result
