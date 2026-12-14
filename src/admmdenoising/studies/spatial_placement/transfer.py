"""Post-freeze source adapter. No E11 code is imported and no scores select jobs."""

import hashlib
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.paths import archive_run_id
from admmdenoising.studies.intermediate_training.data import (
    check,
    digest,
    immutable,
    now,
    read_json,
    read_rows,
    sha256,
    verify,
)

from .design import (
    ACCESS,
    CFG,
    DEV,
    GROUPS,
    OUT,
    REFS,
    ROAD,
    ROLES,
    SEEDS,
    TEST,
    gate,
    hashes,
    verify_files,
)
from .dev import membership

R = Path("results/records/held_out_test")
H = Path("report/followups/E11/e11-20261212-155140")
E10_CLOSE = "f66c5a40545bf178d0d078af155a5a6a532b01edc3fcd2c27385990f731b0640"
E11_CLOSE = "19f9c183db2b4de60c9fb4592c1f6fc88cd7b315b51c512cd808388d768a01df"
E11_LOCK = "947fa20b12baee87e0a2b9dbff408db72cbfdf0553b22122aae44752fd4222d7"
E11_VERIFY = "dcd2e2c594a2a0558a75c0ee90540b002db9cf25dd82b24ace1cb520f6fa784c"
HISTORICAL = "16d9a65e9897f379523c59123821fbf86a417e43cdb98dee723934092c36c5e3"
PROVENANCE = OUT / TEST / "sources-v2.json"


def e10_inputs(run):
    """Verify the E10 plan and obtain its approved observations and file identities."""
    from admmdenoising.studies.held_out_test import data as e10

    check(e10.REP == R and e10.locked() == CFG["E10_plan"], "E10 lock")
    verify(R / "closeout.json", E10_CLOSE)
    seal = read_json(R / "closeout.json")
    original = subprocess.check_output(["git", "show", "4905153:" + ROAD.as_posix()])
    check(
        hashlib.sha256(original).hexdigest() == HISTORICAL == seal["sha256"][ROAD.as_posix()],
        "E10 roadmap",
    )
    verify_files({p: h for p, h in seal["sha256"].items() if p != ROAD.as_posix()})
    audit = read_json(R / TEST / "verification.json")
    verify_files(audit["artifacts"])
    coverage = read_json(R / TEST / "coverage.json")
    check(
        audit["passed"]
        and audit["lock"] == coverage["lock"] == seal["lock"] == CFG["E10_plan"]
        and audit["observations"] == coverage["cases"] == 120
        and coverage["parents"] == 20
        and not coverage["missing"]
        and coverage["verified"] == 4560,
        "E10 coverage",
    )
    complete = read_json(R / TEST / "trained-complete.json")
    p = R / TEST / "trained-plan.json"
    verify(p, complete["plan"])
    policy = read_json(p)["policy"]
    verify_files(policy["code"])
    verify(R / "run.json", policy["run_sha256"])
    check(policy["lock"] == CFG["E10_plan"] and policy["split"] == TEST, "Trained plan")
    reader = e10.Reader(TEST)
    cases = reader.cases
    check(
        cases == read_json(R / "analysis-plan.json")["test_cases"]
        and set(complete["receipts"]) == {e["case"] for e in cases},
        "Test cases",
    )
    frozen = e10.run()
    check(
        frozen["config"]["training_seeds"] == SEEDS and "FP32" in frozen["config"]["precision"],
        "CPU",
    )
    check(cases == [e for e in e10.metadata() if e["split"] == TEST], "Rebuilt v2 split metadata")
    other = {e["parent"] for e in frozen["cases"] if e["split"] in ("train-v2", DEV)}
    check(len(other) == 50 and other.isdisjoint(e["parent"] for e in cases), "Train/dev separation")
    draws = membership(cases, TEST)
    check(draws.isdisjoint(membership(run["entries"], DEV)), "Draw collision")
    return reader, dict(
        closeout=E10_CLOSE,
        plan=CFG["E10_plan"],
        historical_roadmap=HISTORICAL,
        test_render_seeds=len(draws),
        disjoint_train_dev_parents=len(other),
        files=hashes(
            [
                R / "run.json",
                R / "method-registry.json",
                R / TEST / "verification.json",
                R / TEST / "per-case.csv.gz",
                R / TEST / "trained-complete.json",
                p,
            ]
        ),
    )


def pooled_inputs(run, cases):
    """Check whether completed E11 pooled predictions are available for reuse."""
    if not (H.parent / "HANDOFF.md").is_file() or not (H / "closeout.json").is_file():
        return None
    verify(H / "closeout.json", E11_CLOSE)
    docs = read_json(H / "closeout.json")["hashes"]
    verify_files({p: h for p, h in docs.items() if Path(p).is_relative_to(H.parent)})
    verify(H / "run.json", E11_LOCK)
    verify(H / "verification.json", E11_VERIFY)
    mark = read_json(H / "verification.json")
    check(
        mark["passed"] and mark["lock"] == read_json(H / "production.json")["lock"] == E11_LOCK,
        "E11 verification",
    )
    text = (H.parent / "HANDOFF.md").read_text(encoding="utf8")
    check(H.name in text and E11_LOCK in text and E11_VERIFY in text, "E11 handoff")
    source = read_json(H / "run.json")
    c = source["config"]
    check(
        c["rho"] == 0.5
        and c["step"] == 8
        and c["alpha_W"]["P"] == 0.9
        and c["training_seeds"] == SEEDS
        and c["e10_lock"] == CFG["E10_plan"]
        and c["split"] == TEST
        and source["cases"] == cases
        and c["model"]
        == dict(
            alpha_C=0.9,
            conditioning="spatial",
            distribution="mixed",
            knee=0.12,
            sigma_255=15,
            update=1000,
            white=4.0,
        )
        and source["precision"]
        == "PyTorch CPU FP32 channels last, eval, inference mode, deterministic"
        and all(source["models"][str(s)] == run["models"][f"mixed-{s}-spatial"] for s in SEEDS),
        "E11 model or settings",
    )
    return dict(
        closeout=E11_CLOSE,
        run=E11_LOCK,
        verification=E11_VERIFY,
        files=hashes(
            [
                H / "per-case.csv.gz",
                H / "production.json",
                H / "traces.csv.gz",
                H.parent / "HANDOFF.md",
            ]
        ),
    )


def index_rows(p, selection):
    # Retain identity columns only. Primary scores come from decoding the predictions again.
    """Index selected archival methods by case, training seed and conditioning."""
    out = defaultdict(dict)
    for r in read_rows(p / "per-case.csv.gz"):
        if r["group"] not in selection:
            continue
        pair = r["case"], int(r["training_seed"]), r["conditioning"], selection[r["group"]]
        check(
            r["reference"] in REFS and r["reference"] not in out[pair] and r["split"] == TEST, pair
        )
        out[pair][r["reference"]] = {
            k: r.get(k)
            for k in (
                "run",
                "case",
                "parent",
                "split",
                "spp",
                "repeat",
                "first_seed",
                "input_sha256",
                "ref_a_sha256",
                "ref_b_sha256",
                "manifest_sha256",
                "method",
                "model",
                "group",
                "model_sha256",
                "checkpoint",
                "backend",
                "conditioning",
                "sigma_255",
                "alpha",
                "alpha_C",
                "uses_reference",
                "status",
                "solver",
                "array",
                "prediction",
                "prediction_sha256",
                "archive_sha256",
                "c_sha256",
                "w_sha256",
                "step",
                "rho",
                "target_sha256",
                "input_digest",
                "receipt_sha256",
                "direct_sha256",
                "training_seed",
            )
        }
    return dict(out)


def plan_reuse(reader, pooled):
    """Separate complete pooled archives from predictions requiring fresh evaluation."""
    available, missing = [], []
    index = index_rows(H, {"mixed-spatial/pooled@0.5": "P"}) if pooled else {}
    for e in reader.cases:
        for s in SEEDS:
            key = e["case"], s, "spatial", "P"
            if key in index:
                # Reusing pixels requires a complete score history for
                # both references and their mean.
                check(set(index[key]) == set(REFS), "Partial E11 references")
                p = Path(index[key]["mean"]["prediction"])
                if all(
                    f.is_file() for f in (p, p.parent / "receipt.json", p.parent / "record.json")
                ):
                    available.append(list(key))
                    continue
            missing.append(list(key))
    check(len(available) + len(missing) == 360, "Cache plan")
    return available, missing


def prepare(run):
    """Bind the transfer source inventory and count missing computations."""
    h = gate()
    reader, e10 = e10_inputs(run)
    pooled = pooled_inputs(run, reader.cases)
    available, missing = plan_reuse(reader, pooled)
    policy = dict(
        lock=h,
        access=sha256(ACCESS),
        reader=sha256(Path(__file__)),
        cases=reader.cases,
        E10=e10,
        E11=pooled,
        reuse=available,
        compute_missing=missing,
        roles=ROLES[TEST],
        uniform="E10 records C as a scalar. Verify None and the registered sigma, hash the FP32 broadcast.",
    )
    prior = PROVENANCE.with_name("sources.json")
    if prior.exists():
        # Preserve the first, pre-pilot source pin. Only adapter code and its schema note differ.
        verify(prior, "31e6b464f3a2bef3ee5f706df7dd4228554e9111867920e60a30c38e7bae5f56")
        old = read_json(prior)["policy"]
        check(
            all(policy[k] == v for k, v in old.items() if k != "reader"),
            "Changed transfer data or jobs",
        )
    if not PROVENANCE.exists():
        immutable(PROVENANCE, dict(policy=policy, utc=now()))
    check(read_json(PROVENANCE)["policy"] == policy, "Changed sources")
    print(
        "E10 locked, 120 cases, 720 O. E11 P candidates",
        len(available),
        "compute",
        len(missing),
        flush=True,
    )
    return reader.cases, len(missing)


def conditioning_hash(item, rows, g, k):
    """Check the scalar or spatial receipt before comparing conditioning across methods."""
    ch = item["c_sha256"]
    if g == "uniform":
        # The pinned e06_engine.array_hash returns None for scalar C in E10.
        # Check both source representations before expanding the registered constant.
        check(
            k != "P"
            and ch is None
            and all(r["c_sha256"] == "" for r in rows.values())
            and item["sigma_255"] == 15
            and item["alpha_C"] == 0
            and item["conditioning"] == "uniform",
            "Uniform scalar provenance",
        )
        ch = digest(np.full((256, 256), item["sigma_255"] / 255, dtype=np.float32))
    else:
        check(isinstance(ch, str) and len(ch) == 64, "Missing spatial C")
    return ch


class Transfer:
    """Read a single paired E10/E11 archive per observation. References have their own method."""

    def __init__(self, run):
        """Open the locked test reader and index inherited model and completion records."""
        h = gate()
        from admmdenoising.studies.held_out_test.data import Reader, locked

        check(locked() == CFG["E10_plan"], "Plan")
        self.reader = Reader(TEST)
        self.cases = self.reader.cases
        self.models = run["models"]
        policy = read_json(PROVENANCE)["policy"]
        check(
            policy["lock"] == h
            and policy["reader"] == sha256(Path(__file__))
            and policy["cases"] == self.cases
            and policy["roles"] == ROLES[TEST]
            and policy["access"] == sha256(ACCESS),
            "Test pin",
        )
        self.reuse = {tuple(key) for key in policy["reuse"]}
        self.missing = {tuple(key) for key in policy["compute_missing"]}
        check(
            not self.reuse.intersection(self.missing)
            and self.reuse | self.missing
            == {(e["case"], s, "spatial", "P") for e in self.cases for s in SEEDS},
            "Availability",
        )
        verify_files(policy["E10"]["files"])
        self.trained = read_json(R / TEST / "trained-complete.json")
        self.registered = {m["method"]: m for m in read_json(R / "method-registry.json")}
        self.ledger = index_rows(
            R / TEST,
            {f"mixed-{g}/{a}": k for g in GROUPS for a, k in (("single", "O"), ("firefly", "F1"))},
        )
        check(
            len(self.ledger) == 1440 and all(len(v) == 3 for v in self.ledger.values()), "E10 cache"
        )
        if self.reuse:
            verify_files(policy["E11"]["files"])
            self.prod = read_json(H / "production.json")
            self.ledger.update(index_rows(H, {"mixed-spatial/pooled@0.5": "P"}))
        self.current = None

    def load(self, e):
        """Restrict inference inputs to the approved test observation list."""
        check(e in self.cases and e["split"] == TEST, "Test only")
        bundle = self.reader.load(e)
        self.current = None
        self.inputs = {
            k: digest(bundle[k])
            for k in ("beauty", "samples", "albedo", "normal", "depth", "valid")
        }
        return bundle

    def targets(self, e):
        """Keep reference loading separate from model inputs."""
        check(e in self.cases and e["split"] == TEST, "Test only")
        return self.reader.targets(e)

    def source(self, e, key, doc, z, receipt, path, archive):
        """Verify a reused prediction against the ledger, model identity and conditioning receipt."""
        case, s, g, k = key
        check(
            case == e["case"]
            and g in GROUPS
            and s in SEEDS
            and (k in ("O", "F1") or key in self.reuse),
            key,
        )
        rows = self.ledger[key]
        name = rows["mean"]["array"]
        item = doc["predictions"][name]
        model = self.models[f"mixed-{s}-{g}"]
        solver = {"O": "single", "P": "pooled", "F1": "firefly"}[k]
        step = 1 if k == "O" else 8
        rho = {"O": "", "P": "0.5", "F1": "1.0"}[k]
        image = z[name]
        digest_z = digest(image)
        ch = conditioning_hash(item, rows, g, k)
        check(
            item["prediction_sha256"] == digest_z
            and item["status"] == "ok"
            and item["step"] == step
            and item["input_digest"] == self.inputs["beauty"],
            "Source record",
        )
        if k != "P":
            registration = self.registered[name]
            check(
                all(item[f] == v for f, v in registration.items())
                and item["model_sha256"] == model["model_sha256"]
                and item["checkpoint"] == model["checkpoint_sha256"]
                and item["model"] == model["id"]
                and item["training_seed"] == s
                and item["solver"] == solver
                and item["conditioning"] == g
                and item["rho"] == (1.0 if k == "F1" else None),
                "E10 method",
            )
        else:
            check(item["algorithm"] == "pooled" and name == f"{s}-P", "E11 source")
        targets = {}
        for ref, r in rows.items():
            check(
                r["prediction"] == path.as_posix()
                and r["archive_sha256"] == archive
                and r["run"] == (H.name if k == "P" else archive_run_id(R))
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
                and r["c_sha256"] == (item["c_sha256"] or "")
                and r["w_sha256"] == (item["w_sha256"] or "")
                and r["solver"] == solver
                and r["status"] == "ok"
                and r["rho"] == rho
                and r["step"] == str(step)
                and float(r["alpha_C"]) == CFG["alpha_C"][g]
                and r["alpha"] == ("" if k == "O" else "0.9")
                and r["sigma_255"] == "15"
                and r["uses_reference"] == "False"
                and (
                    k != "P"
                    or (
                        r["direct_sha256"] == item["direct_sha256"]
                        and r["receipt_sha256"] == receipt
                    )
                ),
                ("Archive identity", key, ref),
            )
            targets[ref] = r["target_sha256"]
        if k == "P":
            check(doc["targets"] == targets, "E11 targets")
        return image, dict(
            source=r["run"],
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

    def cached(self, e, seed, parity=False):
        """Recover a training seed's matched controls from the current case archive."""
        case = e["case"]
        check(
            e in self.cases
            and seed in SEEDS
            and (not parity or (e["parent"] == self.cases[0]["parent"] and e["repeat"] == 1)),
            "Test parity allowlist",
        )
        if self.current == (case, parity):
            return self.cache[seed]
        self.cache = {s: {} for s in SEEDS}
        for is_p in (False, True):
            if is_p:
                group = [
                    (case, s, "spatial", "P")
                    for s in SEEDS
                    if (case, s, "spatial", "P") in self.reuse
                ]
                if not group:
                    continue
                d = Path("artifacts/training/followups/E11") / H.name / TEST / case
                rh = verify(d / "receipt.json", self.prod["receipts"][case])
                rc = read_json(d / "receipt.json")
                verify(d / "record.json", rc["record"])
                doc = read_json(d / "record.json")
                check(rc["lock"] == doc["lock"] == E11_LOCK, "E11 receipt")
                archive = doc["archive_sha256"]
            else:
                group = [
                    (case, s, g, k)
                    for s in SEEDS
                    for g in GROUPS
                    for k in (("O", "F1") if parity else ("O",))
                ]
                d = (
                    Path("artifacts/training/followups/E10")
                    / archive_run_id(R)
                    / TEST
                    / "trained"
                    / case
                )
                rh = verify(d / "receipt.json", self.trained["receipts"][case])
                doc = read_json(d / "receipt.json")
                check(
                    doc["stage"] == "trained"
                    and doc["plan"] == self.trained["plan"]
                    and doc["inputs"] == self.inputs,
                    "E10 receipt",
                )
                archive = doc["sha256"]
            path = d / "linear.npz"
            check(doc["case"] == e, "Case")
            verify(path, archive)
            with np.load(path, allow_pickle=False) as z:
                for key in group:
                    _, s, g, k = key
                    img, m = self.source(e, key, doc, z, rh, path, archive)
                    if k != "O":
                        _, direct = self.cache[s][g, "O"]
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
                        if k == "P":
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
                    self.cache[s][g, k] = img, m
        self.current = (case, parity)
        return self.cache[seed]
