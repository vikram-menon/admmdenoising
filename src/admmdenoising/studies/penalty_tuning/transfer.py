"""Post-freeze test adapter. No data or ledger access at import time."""

import sys
from pathlib import Path

import numpy as np

from admmdenoising.paths import archive_run_id, source_file
from admmdenoising.studies.intermediate_training.data import (
    check,
    digest,
    immutable,
    now,
    read_json,
    sha256,
    verify,
)

from .design import (
    ACCESS,
    ARMS,
    CFG,
    ID,
    LOCK,
    OUT,
    REFS,
    SEEDS,
    TEST,
    WORK,
    hashes,
    progress,
    verify_files,
)
from .lock import gate
from .roles import cache, independently_check

PROVENANCE = OUT / TEST / "sources.json"


def labels(settings):
    """Translate reusable half-penalty methods to their archived training labels."""
    return {"mixed-spatial/" + ARMS[k[0]] + "@0.5": k for k in settings if k.endswith("@0.5")}


def prepare(run):
    """Check the transfer plan and return approved cases and prediction counts."""
    h = gate()
    from admmdenoising.studies.spatial_placement.transfer import (
        H,
        R,
        e10_inputs,
        index_rows,
        pooled_inputs,
    )

    from .verify import save

    spec = read_json(LOCK)["spec"]["test"]
    settings = independently_check(spec, spec["scalar"], spec["pooled"])
    reader, e10 = e10_inputs(run)
    # Check E11's sealed handoff and models only when the lock actually asks for a 0.5 loop.
    requested = labels(settings)
    e11 = pooled_inputs(run, reader.cases) if requested else None
    available = set()
    if e11:
        source = read_json(H / "run.json")
        check(float(source["config"]["alpha_W"]["S"]) == 0.0, "E11 scalar weight strength")
        index = index_rows(H, requested)
        for arm in requested.values():
            subset = [
                index[e["case"], s, "spatial", arm]
                for e in reader.cases
                for s in SEEDS
                if (e["case"], s, "spatial", arm) in index
            ]
            if not subset:
                continue
            check(
                len(subset) == 360 and all(set(g) == set(REFS) for g in subset),
                "Partial E11 setting",
            )
            if all(Path(g["mean"]["prediction"]).is_file() for g in subset):
                available.add(arm)
    decision = cache(settings, available)
    policy = dict(
        lock=h,
        access=sha256(ACCESS),
        reader=sha256(Path(__file__)),
        cases=reader.cases,
        E10=e10,
        E11=e11,
        settings=settings,
        cache=decision,
        handoff_present=(H.parent / "HANDOFF.md").is_file(),
        requested=list(requested.values()),
        shared_checks=hashes([source_file("e12_transfer.py"), source_file("e10_data.py")]),
    )
    if not PROVENANCE.exists():
        immutable(PROVENANCE, dict(utc=now(), command=sys.orig_argv, **policy))
    rec = read_json(PROVENANCE)
    check(rec == dict(utc=rec["utc"], command=rec["command"], **policy), "Changed transfer sources")
    rows = []
    first = {}
    for role in CFG["test_roles"]:
        arm = spec["roles"][role]
        direct, hit = arm == "O", arm in available
        where = archive_run_id(R) if direct else H.name if hit else ID
        root = (
            Path("artifacts/training/followups/E10") / where / TEST / "trained"
            if direct
            else Path("artifacts/training/followups/E11") / where / TEST
            if hit
            else WORK / TEST / "fixed"
        )
        rows.append(
            dict(
                role=role,
                arm=arm,
                solver="single" if direct else ARMS[arm[0]],
                rho=arm[2:],
                step=1 if direct else 8,
                source=where,
                root=root.as_posix(),
                decision="reuse" if direct or hit else "compute",
                alias_of=first.get(arm),
                distinct_predictions=0 if arm in first else 360,
            )
        )
        first[arm] = role
    save(OUT / TEST / "roles.csv", rows)
    progress(
        "test cache verified by source, before pixel replay",
        0,
        spec["expected"]["predictions"],
        remaining=decision["new"],
    )
    print("E10 verified, fixed roles", settings, decision, flush=True)
    return reader.cases, spec["expected"]["predictions"]


class Transfer:
    """Provide test inputs and cached predictions under the frozen transfer plan."""

    def __init__(self, run):
        """Index locked test cases and reusable trained model outputs."""
        h = gate()
        from admmdenoising.studies.held_out_test.data import Reader, locked
        from admmdenoising.studies.spatial_placement.transfer import H, R, index_rows

        check(locked() == CFG["E10_plan"], "Original E10 plan")
        self.reader = Reader(TEST)
        self.cases = self.reader.cases
        self.models = run["models"]
        policy = read_json(PROVENANCE)
        spec = read_json(LOCK)["spec"]["test"]
        self.settings = spec["settings"]
        check(
            policy["lock"] == h
            and policy["reader"] == sha256(Path(__file__))
            and policy["cases"] == self.cases
            and policy["settings"] == self.settings
            and policy["access"] == sha256(ACCESS),
            "Changed test pin",
        )
        verify_files(policy["shared_checks"])
        verify_files(policy["E10"]["files"])
        self.trained = read_json(R / TEST / "trained-complete.json")
        self.registered = {m["method"]: m for m in read_json(R / "method-registry.json")}
        self.ledger = index_rows(
            R / TEST, {"mixed-spatial/single": "O", "mixed-spatial/firefly": "F@1"}
        )
        check(
            len(self.ledger) == 720 and all(set(v) == set(REFS) for v in self.ledger.values()),
            "E10 rows",
        )
        self.hits = policy["cache"]["E11"]
        self.missing = policy["cache"]["compute"]
        check(policy["cache"] == cache(self.settings, set(self.hits)), "Changed transfer cache")
        if self.hits:
            verify_files(policy["E11"]["files"])
            self.prod = read_json(H / "production.json")
            self.ledger.update(index_rows(H, labels(self.hits)))
        self.inputs = {}
        self.current = None

    def load(self, e):
        """Reject cases outside the transfer reader's test inventory."""
        check(e in self.cases and e["split"] == TEST, "Test observations only")
        bundle = self.reader.load(e)
        self.inputs[e["case"]] = {
            k: digest(bundle[k])
            for k in ("beauty", "samples", "albedo", "normal", "depth", "valid")
        }
        return bundle

    def targets(self, e):
        """Read both references and their mean through the locked reader."""
        check(e in self.cases and e["split"] == TEST, "Test references only")
        return self.reader.targets(e)

    def source(self, e, seed, arm, doc, z, receipt, path, archive):
        """Validate an inherited prediction against its receipt and training lineage."""
        from admmdenoising.studies.spatial_placement.transfer import H, R

        e11 = arm in self.hits
        check(arm in ("O", "F@1") or e11, arm)
        rows = self.ledger[e["case"], seed, "spatial", arm]
        check(set(rows) == set(REFS), "Reference identities")
        name = rows["mean"]["array"]
        item = doc["predictions"][name]
        model = self.models[f"mixed-{seed}-spatial"]
        solver = "single" if arm == "O" else ARMS[arm[0]]
        step = 1 if arm == "O" else 8
        rho = None if arm == "O" else float(arm[2:])
        image = z[name]
        digest_z = digest(image)
        ch = item["c_sha256"]
        check(
            isinstance(ch, str)
            and len(ch) == 64
            and item["prediction_sha256"] == digest_z
            and item["status"] == "ok"
            and item["step"] == step
            and item["input_digest"] == self.inputs[e["case"]]["beauty"],
            "Source record",
        )
        if not e11:
            registration = self.registered[name]
            check(
                all(item[f] == v for f, v in registration.items())
                and item["model_sha256"] == model["model_sha256"]
                and item["checkpoint"] == model["checkpoint_sha256"]
                and item["model"] == model["id"]
                and item["training_seed"] == seed
                and item["solver"] == solver
                and item["conditioning"] == "spatial"
                and item["rho"] == rho,
                "E10 method",
            )
        else:
            check(
                item["algorithm"] == solver and name == f"{seed}-{arm[0]}" and rho == 0.5,
                "E11 solver",
            )
        targets = {}
        for ref, r in rows.items():
            check(
                r["prediction"] == path.as_posix()
                and r["archive_sha256"] == archive
                and r["run"] == (H.name if e11 else archive_run_id(R))
                and r["prediction_sha256"] == digest_z
                and r["array"] == name
                and r["input_digest"] == item["input_digest"]
                and all(
                    r[f] == str(e[f])
                    for f in (
                        "input_sha256",
                        "ref_a_sha256",
                        "ref_b_sha256",
                        "manifest_sha256",
                        "spp",
                        "repeat",
                        "parent",
                        "first_seed",
                        "case",
                    )
                )
                and r["model_sha256"] == model["model_sha256"]
                and r["model"] == model["id"]
                and r["checkpoint"] == model["checkpoint_sha256"]
                and r["backend"] == "PyTorch CPU FP32"
                and r["c_sha256"] == ch
                and r["w_sha256"] == (item["w_sha256"] or "")
                and r["solver"] == solver
                and r["status"] == "ok"
                and r["step"] == str(step)
                and (r["rho"] == "" if rho is None else float(r["rho"]) == rho)
                and float(r["alpha_C"]) == 0.9
                and (
                    r["alpha"] == "" if arm == "O" else float(r["alpha"]) == CFG["alpha_W"][arm[0]]
                )
                and r["sigma_255"] == "15"
                and r["uses_reference"] == "False"
                and (
                    not e11
                    or (
                        r["direct_sha256"] == item["direct_sha256"]
                        and r["receipt_sha256"] == receipt
                    )
                ),
                ("Archive identity", e["case"], seed, arm, ref),
            )
            targets[ref] = r["target_sha256"]
        if e11:
            check(doc["targets"] == targets, "E11 targets")
        return image, dict(
            source=rows["mean"]["run"],
            prediction=path.as_posix(),
            array=name,
            archive_sha256=archive,
            receipt_sha256=receipt,
            trace=item["trace"],
            c_sha256=ch,
            w_sha256=item["w_sha256"],
            input_digest=item["input_digest"],
            prediction_sha256=digest_z,
            direct_sha256=item.get("direct_sha256", digest_z),
            target_hashes=targets,
            model_sha256=model["model_sha256"],
        )

    def cached(self, e, seed, block):
        """Collect the allowed direct and iterative controls for one case and fit."""
        from admmdenoising.studies.spatial_placement.transfer import E11_LOCK, H, R

        case = e["case"]
        parity = block == "parity"
        check(
            e in self.cases
            and seed in SEEDS
            and block in ("fixed", "parity")
            and (not parity or (e["parent"] == self.cases[0]["parent"] and e["repeat"] == 1)),
            "Test allowlist",
        )
        if self.current == (case, block):
            return self.cache[seed]
        self.cache = {s: {} for s in SEEDS}
        for e11 in (False, True):
            if e11:
                if parity or not self.hits:
                    continue
                group = self.hits
                d = Path("artifacts/training/followups/E11") / H.name / TEST / case
                rh = verify(d / "receipt.json", self.prod["receipts"][case])
                rc = read_json(d / "receipt.json")
                verify(d / "record.json", rc["record"])
                doc = read_json(d / "record.json")
                check(rc["lock"] == doc["lock"] == E11_LOCK, "E11 receipt")
                archive = doc["archive_sha256"]
            else:
                group = ("O", "F@1") if parity else ("O",)
                d = (
                    Path("artifacts/training/followups/E10")
                    / archive_run_id(R)
                    / TEST
                    / "trained"
                    / case
                )
                # Check the enclosing archive against the training-stage receipt before validating
                # individual arrays and their conditioning fields.
                rh = verify(d / "receipt.json", self.trained["receipts"][case])
                doc = read_json(d / "receipt.json")
                check(
                    doc["stage"] == "trained"
                    and doc["plan"] == self.trained["plan"]
                    and doc["inputs"] == self.inputs[case],
                    "E10 receipt",
                )
                archive = doc["sha256"]
            path = d / "linear.npz"
            check(doc["case"] == e, "Case")
            verify(path, archive)
            with np.load(path, allow_pickle=False) as z:
                for s in SEEDS:
                    for arm in group:
                        img, m = self.source(e, s, arm, doc, z, rh, path, archive)
                        if arm != "O":
                            _, direct = self.cache[s]["O"]
                            check(
                                all(
                                    m[f] == direct[f]
                                    for f in (
                                        "model_sha256",
                                        "c_sha256",
                                        "input_digest",
                                        "target_hashes",
                                    )
                                ),
                                "Pair mismatch",
                            )
                            if e11:
                                check(
                                    m["direct_sha256"] == direct["prediction_sha256"]
                                    and all(
                                        m["trace"][0][f] == direct["trace"][0][f]
                                        for f in (
                                            "denoiser_seconds",
                                            "above_white",
                                            "clipped",
                                            "negative",
                                            "step",
                                        )
                                    ),
                                    "E11 O trace",
                                )
                            else:
                                m["direct_sha256"] = direct["prediction_sha256"]
                        self.cache[s][arm] = img, m
        self.current = (case, block)
        return self.cache[seed]
