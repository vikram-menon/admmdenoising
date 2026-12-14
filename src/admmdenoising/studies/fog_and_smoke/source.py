"""Read-only provenance checks for the three archived E14 arms."""

import hashlib
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from admmdenoising.studies.held_out_test import data as d

from .metrics import ARMS, diagnostics

CONFIG = Path("configs/protocols/fog_and_smoke.json")
C = d.read(CONFIG)
SPLITS = tuple(C["volumes"])
ROADMAP = "report/EXPERIMENT_ROADMAP.md"
E8_LEDGER = d.V8 / "per-case.csv.gz"
E8_ARCHIVES = d.V8 / "archives.csv"
INVENTORY = d.V5 / "inventory.csv"
REGISTRY = d.REP / "method-registry.json"


def protocol():
    """Fingerprint only the roadmap passages that define this analysis."""
    text = Path(ROADMAP).read_text(encoding="utf8")

    def section(start, end):
        """Hash the text delimited by the two protocol markers."""
        part = text.split(start, 1)[1].split(end, 1)[0]
        assert part and end in text
        return hashlib.sha256(part.strip().encode()).hexdigest()

    return {
        "final-four": section('<a id="final-four">', "| ID | Status"),
        "schedule": section("**Schedule.**", "### Paste one prompt"),
        "final-protocol": section('<a id="final-protocol">', '<a id="e11">'),
        "e14": section('<a id="e14">', '<a id="final-closeout">'),
        "final-closeout": section('<a id="final-closeout">', "### Final results log"),
    }


def history():
    """Check inherited locks and evidence against the configured source digests."""
    pins = C["sources"]
    lock = d.locked()
    assert lock == pins["e10_lock"]
    d.check(d.REP / "closeout.json", pins["e10_closeout"])
    seal = d.read(d.REP / "closeout.json")
    assert seal["lock"] == lock
    historic = hashlib.sha256(
        subprocess.check_output(["git", "show", "4905153:" + ROADMAP])
    ).hexdigest()
    assert historic == pins["roadmap_4905153"] == seal["sha256"][ROADMAP]
    run = d.run()
    assert run["sources"][ROADMAP] == seal["pre_closeout_roadmap_sha256"]
    # E10's initialization recorded its earlier pre-closeout roadmap separately.
    verified = {}
    for name, group in (
        ("seal", seal["sha256"]),
        ("sources", run["sources"]),
        ("provenance", run["provenance"]),
        ("dependencies", run["dependencies"]),
        ("dirty", run["dirty_hashes"]),
    ):
        verified[name] = len(d.checked({k: h for k, h in group.items() if k != ROADMAP}))
    assert d.metadata() == run["cases"]
    d.check(INVENTORY, pins["inventory"])
    d.check(d.V8 / "closeout.json", pins["e08_closeout"])
    old = d.read(d.V8 / "closeout.json")["sha256"]
    for p in (E8_LEDGER, E8_ARCHIVES):
        d.check(p, old[p.as_posix()])
    for split in SPLITS:
        f = d.REP / split / "verification.json"
        d.check(f, seal["sha256"][f.as_posix()])
        v = d.read(f)
        assert v["passed"] and v["split"] == split and v["observations"] == 120
        assert v["lock"] == (lock if split == d.TEST else None)
        verified[split] = len(d.checked(v["artifacts"]))
        for key in (
            "per-case.csv.gz",
            "regional.csv",
            "core-complete.json",
            "core-plan.json",
            "coverage.json",
        ):
            assert (f.parent / key).as_posix() in v["artifacts"]
    return dict(
        lock=lock,
        historical_roadmap=historic,
        pre_closeout_hash_in_seal=run["sources"][ROADMAP],
        current_file_checks=verified,
        disjoint_seeds=22960,
        unique_layouts=90,
    )


def indexed(records, keys):
    """Build a unique lookup keyed by the specified ledger columns."""
    out = {}
    for row in records:
        key = tuple(row[k] for k in keys)
        assert key not in out, key
        out[key] = row
    return out


def compare(value, expected, name):
    """Compare exported values while preserving the distinction between missing and zero."""
    if value is None:
        assert expected in (None, ""), (name, value, expected)
    elif isinstance(value, (str, bool)) or isinstance(expected, bool):
        assert str(value) == str(expected), (name, value, expected)
    elif isinstance(value, int):
        assert value == float(expected), (name, value, expected)
    else:
        assert abs(float(value) - float(expected)) <= 1e-9, (name, value, expected)


class Archives:
    """Join the three archived methods to their inputs and original score ledgers."""

    def __init__(self):
        """Verify the source history and index both splits by observation and method."""
        self.history = history()
        assert SPLITS == (d.TEST, d.AUDIT)
        self.readers = {s: d.Reader(s) for s in SPLITS}
        self.cases = []
        self.ledger, self.receipts, self.plans = {}, {}, {}
        self.registry = {}
        methods = d.read(REGISTRY)
        for a, (group, name, solver, k, rho, alpha) in C["arms"].items():
            (spec,) = [v for v in methods if v["method"] == name]
            self.registry[a] = spec
            assert spec["alias"] == spec["group"] == group
            assert [spec[x] for x in ("solver", "step", "rho", "alpha")] == [solver, k, rho, alpha]
            assert spec["checkpoint"] == C["sources"]["checkpoint"] and spec["model"] == "frozen"
            assert (
                spec["conditioning"] == "uniform"
                and spec["sigma_255"] == 10
                and not spec["alpha_C"]
            )
            assert spec["training_seed"] is None and not spec["uses_reference"]
            assert spec["backend"] == "DirectML RX 6800S"
        inv = indexed(d.rows(INVENTORY), ["split", "parent"])
        assert len(inv) == 90
        ids = {v["method"] for v in self.registry.values()}
        keys = ("split", "case", "method", "reference")
        self.earlier = indexed((r for r in d.rows(E8_LEDGER) if r["method"] in ids), keys)
        self.old_files = indexed(
            (r for r in d.rows(E8_ARCHIVES) if r["archive_id"] == "frozen"), ["case"]
        )
        assert len(self.earlier) == 1080 and len(self.old_files) == 120
        self.paths = [d.RUNFILE, d.PLAN, INVENTORY, REGISTRY, E8_LEDGER, E8_ARCHIVES]
        for s in SPLITS:
            folder = d.REP / s
            entries = sorted(self.readers[s].cases, key=lambda v: v["case"])
            self.cases.extend(entries)
            assert Counter(e["integrator"] for e in entries) == {"path": 108, "volpath": 12}
            assert {e["parent"] for e in entries if e["integrator"] == "volpath"} == set(
                C["volumes"][s]
            )
            assert len({e["parent"] for e in entries}) == 20
            for e in entries:
                meta = inv[s, e["parent"]]
                for key in (
                    "split",
                    "family",
                    "integrator",
                    "parent",
                    "manifest_sha256",
                    "reference_spp",
                ):
                    assert str(e[key]) == meta[key]
                assert (e["family"] == "media") == (e["integrator"] == "volpath")
                assert e["reference_spp"] == C["reference_spp"].get(s + "/" + e["parent"], 4096)
            self.paths.extend(
                folder / name
                for name in (
                    "per-case.csv.gz",
                    "verification.json",
                    "regional.csv",
                    "core-complete.json",
                    "core-plan.json",
                    "coverage.json",
                )
            )
            core = d.read(folder / "core-complete.json")
            self.receipts[s] = core["receipts"]
            self.plans[s] = d.check(folder / "core-plan.json", core["plan"])
            assert len(core["receipts"]) == 120
            ledger = indexed(
                (r for r in d.rows(folder / "per-case.csv.gz") if r["method"] in ids), keys
            )
            assert set(ledger) == {
                (s, e["case"], m, ref) for e in entries for m in ids for ref in C["references"]
            }
            if s == d.AUDIT:
                assert set(ledger) == set(self.earlier)
            self.ledger.update(ledger)
        assert len({e["case"] for e in self.cases}) == 240

    def row(self, e, a, ref="mean"):
        """Look up the original score for one case, arm and reference."""
        return self.ledger[e["split"], e["case"], self.registry[a]["method"], ref]

    def identity(self):
        """Describe the exact inputs and method assignments bound to this run."""
        return dict(
            history=self.history,
            files=d.hashes(self.paths),
            registry=self.registry,
            cases=self.cases,
            receipts=self.receipts,
            archives=[
                dict(
                    case=e["case"],
                    split=e["split"],
                    path=self.row(e, "O")["prediction"],
                    sha256=self.row(e, "O")["archive_sha256"],
                    arrays={a: self.row(e, a)["prediction_sha256"] for a in ARMS},
                )
                for e in self.cases
            ],
        )

    def audit(self, e, images):
        """Reconcile reused audit pixels with the earlier prediction archive."""
        old = self.old_files[e["case"],]
        p = Path(old["path"])
        d.check(p, old["archive"])
        for name in ("receipt", "record"):
            d.check(p.with_name(name + ".json"), old[name])
        with np.load(p, allow_pickle=False) as f:
            for a in ARMS:
                for ref in C["references"]:
                    r = self.row(e, a, ref)
                    v = self.earlier[d.AUDIT, e["case"], r["method"], ref]
                    assert v["prediction"] == old["path"] and v["status"] == "ok"
                    for k in (
                        "method",
                        "case",
                        "input_digest",
                        "input_sha256",
                        "ref_a_sha256",
                        "ref_b_sha256",
                        "prediction_sha256",
                        "checkpoint",
                        "conditioning",
                        "c_sha256",
                        "w_sha256",
                        "solver",
                        "sigma_255",
                        "training_seed",
                        "step",
                        "rho",
                    ):
                        assert v[k] == r[k], (e["case"], a, k, v[k], r[k])
                    if ref == "mean":
                        assert (
                            d.digest(f[v["array"]]) == d.digest(images[a]) == r["prediction_sha256"]
                        )

    def load(self, e):
        """Verify and load the noisy frame, predictions, targets and sample diagnostics."""
        s, case = e["split"], e["case"]
        assert s in SPLITS
        reader = self.readers[s]
        bundle = reader.load(e)
        y = bundle["beauty"]
        score, rse, w = diagnostics(bundle["samples"], C["diagnostics"])
        target = reader.targets(e)
        assert list(target) == C["references"]
        target_ids = {k: d.digest(v) for k, v in target.items()}
        path = Path(self.row(e, "O")["prediction"])
        assert path == d.ART / s / "core" / case / "linear.npz"
        receipt = path.with_name("receipt.json")
        d.check(receipt, self.receipts[s][case])
        record = d.read(receipt)
        assert record["case"] == e and record["stage"] == "core" and record["plan"] == self.plans[s]
        assert record["inputs"] == {k: d.digest(v) for k, v in bundle.items()}
        d.check(path, record["sha256"])
        weights = dict(O=None, S=d.digest(np.full(w.shape, 0.75, "f")), F=d.digest(w))
        images = {}
        with np.load(path, allow_pickle=False) as archive:
            for a in ARMS:
                spec = self.registry[a]
                name = spec["method"]
                item = record["predictions"][name]
                assert all(item[k] == v for k, v in spec.items())
                assert item["status"] == "ok" and item["input_digest"] == record["inputs"]["beauty"]
                # These frozen predictions use uniform noise conditioning. Their archived records
                # have no spatial noise digest even when the solver uses a weight map.
                assert item["w_sha256"] == weights[a] and item["c_sha256"] is None
                assert [v["step"] for v in item["trace"]] == list(range(1, spec["step"] + 1))
                for t in item["trace"]:
                    if a != "O":
                        assert all(
                            np.isfinite(t[k]) and t[k] >= 0
                            for k in (
                                "x_change_rms",
                                "z_change_rms",
                                "u_change_rms",
                                "primal_rms",
                                "dual_rms",
                                "clipped",
                            )
                        )
                for ref in target:
                    r = self.row(e, a, ref)
                    assert (
                        r["run"] == d.RUN
                        and r["prediction"] == path.as_posix()
                        and r["array"] == name
                    )
                    assert (
                        r["archive_sha256"] == record["sha256"]
                        and r["target_sha256"] == target_ids[ref]
                    )
                    for k, v in {**e, **item}.items():
                        if k != "trace":
                            compare(v, r[k], k)
                z = images[a] = archive[r["array"]]
                assert z.dtype == np.float32 and z.shape == (256, 256, 3)
                assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 4.00001
                assert d.digest(z) == item["prediction_sha256"]
        if s == d.AUDIT:
            self.audit(e, images)
        return y, images, target, score, rse, w

    def check_scores(self, e, result):
        """Match the three arms under all three references to the upstream scores."""
        assert len(result["scores"]) == 9
        for row in result["scores"]:
            r = self.row(e, row["arm"], row["reference"])
            for key, value in row.items():
                if key in r:
                    compare(value, r[key], key)
            if e["split"] == d.AUDIT:
                old = self.earlier[d.AUDIT, e["case"], r["method"], row["reference"]]
                for key, value in row.items():
                    if key in old and key != "arm":
                        compare(value, old[key], key)
