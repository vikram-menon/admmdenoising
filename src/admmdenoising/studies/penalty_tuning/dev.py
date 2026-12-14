"""Dev-only cache, joined by case, fit, solver, center and reference."""

from collections import defaultdict
from functools import lru_cache
from statistics import fmean

from admmdenoising.studies.intermediate_training.data import (
    ART,
    REPORT,
    check,
    digest,
    load,
    read_json,
    read_rows,
    targets,
    verify,
)
from admmdenoising.studies.intermediate_training.eval import read_case
from admmdenoising.studies.intermediate_training.sweep_cpu import directory, read_job

from .design import ARMS, DEV, OLD, OLD_SETTINGS, REFS, SEEDS, verify_files

SUP = REPORT.parent / "e09s-20261212"


class Development:
    """Join mixed-spatial development predictions to their original E09 records."""

    def __init__(self, run):
        """Index allowed cases and the relevant trained model scores."""
        self.cases = run["entries"]
        self.models = run["models"]
        check(len(self.cases) == 60 and all(e["split"] == DEV for e in self.cases), "Dev only")
        verify_files(run["provenance"]["ledgers"])
        self.assets = read_json(SUP / "preflight.json")["cases"]
        self.direct = {s: read_json(REPORT / f"mixed-{s}.json") for s in SEEDS}
        self.blocks = {r: read_json(SUP / (r + "-block.json")) for r in OLD}
        self.ledger = defaultdict(dict)
        for rho in [""] + OLD:
            # One-call results have no penalty center and live in the shared control ledger.
            file = SUP / rho / "per-case.csv.gz" if rho else SUP / "controls.csv.gz"
            for r in read_rows(file):
                if (r["distribution"], r["conditioning"]) != ("mixed", "spatial") or (
                    not rho and r["solver"] != "single"
                ):
                    continue
                arm = (
                    next(k for k, v in ARMS.items() if v == r["solver"]) + "@" + rho if rho else "O"
                )
                key = r["case"], int(r["training_seed"]), arm
                check(
                    r["split"] == DEV
                    and r["rho"] == rho
                    and r["reference"] in REFS
                    and r["reference"] not in self.ledger[key],
                    key,
                )
                self.ledger[key][r["reference"]] = r
        check(
            len(self.ledger) == 1800 and all(len(d) == 3 for d in self.ledger.values()),
            "Archive support",
        )

    def load(self, e):
        """Load a verified development observation without its references."""
        check(e in self.cases and e["split"] == DEV, "Dev observation")
        b = load(e, DEV)
        check(digest(b["beauty"]) == self.assets[e["case"]]["raw"], e["case"])
        return b

    def targets(self, e):
        """Read the scoring targets only for a registered development case."""
        check(e in self.cases and e["split"] == DEV, "Dev targets")
        t = targets(e, DEV)
        check(
            {k: digest(v) for k, v in t.items()} == self.assets[e["case"]]["references"],
            "Target mismatch",
        )
        return t

    @lru_cache(maxsize=180)
    def first(self, index, seed):
        """Recover the direct call and its provenance for a particular fit."""
        e = self.cases[index]
        tag = f"mixed-{seed}"
        d = ART / "development" / tag / e["case"]
        ledger = self.direct[seed]
        h = verify(d / "receipt.json", ledger["receipts"][e["case"]])
        rec, images, _ = read_case(tag, e, ledger["inference"], ledger["checkpoint"], arrays=True)
        z = images["spatial-single"]
        return z, self.join(e, seed, "O", rec, d / "predictions.npz", h, digest(z))

    def join(self, e, seed, arm, rec, path, receipt, first):
        """Reconcile a cached prediction with the source ledger and receipt."""
        case = e["case"]
        direct = arm == "O"
        model = self.models[f"mixed-{seed}-spatial"]
        key = "spatial-" + ("single" if direct else ARMS[arm[0]])
        meta = rec["predictions" if direct else "meta"][key]
        t = self.assets[case]["references"]
        rows = self.ledger[case, seed, arm]
        check(
            set(rows) == set(REFS)
            and rec["target_sha256"] == t
            and (
                direct
                or (
                    meta["direct_sha256"] == first
                    and rec["checkpoint"] == model["checkpoint_sha256"]
                )
            ),
            case,
        )
        for ref, r in rows.items():
            check(
                r["prediction"] == path.as_posix()
                and r["array"] == key
                and r["status"] == "ok"
                and r["prediction_sha256"] == meta["prediction_sha256"]
                and r["archive_sha256"] == rec["archive_sha256"]
                and r["model_sha256"] == model["model_sha256"]
                and r["input_digest"] == meta["input_digest"]
                and r["checkpoint"] == self.direct[seed]["checkpoint"] == model["checkpoint_sha256"]
                and r["c_sha256"] == meta["c_sha256"]
                and r["w_sha256"] == (meta["w_sha256"] or "")
                and all(r[n] == str(v) for n, v in e.items())
                and float(r["alpha_C"]) == 0.9
                and int(r["step"]) == (1 if direct else 8)
                and int(r["sigma_255"]) == 15
                and (
                    direct
                    or (
                        r["target_sha256"] == t[ref]
                        and r["direct_sha256"] == first
                        and float(r["alpha_W"]) == (0 if arm[0] == "S" else 0.9)
                    )
                ),
                (case, arm, ref),
            )
        return dict(
            source=rows["mean"]["run"],
            prediction=path.as_posix(),
            array=key,
            archive_sha256=rec["archive_sha256"],
            receipt_sha256=receipt,
            trace=meta["trace"],
            c_sha256=meta["c_sha256"],
            input_digest=meta["input_digest"],
            w_sha256=meta["w_sha256"],
            prediction_sha256=meta["prediction_sha256"],
            direct_sha256=first,
            model_sha256=model["model_sha256"],
            target_hashes=t,
        )

    def cached(self, e, seed, block):
        """Select the reusable penalty settings for this case, fit and block."""
        check(e in self.cases and e["split"] == DEV and seed in SEEDS, "Dev cache allowlist")
        tag = f"mixed-{seed}"
        result = {"O": self.first(self.cases.index(e), seed)}
        for r in OLD if block == "archive" else (["0.5"] if block == "parity" else []):
            dest = directory(e, tag, float(r), False)
            b = self.blocks[r]
            signed = verify(dest / "receipt.json", b["receipts"][e["case"] + "/" + tag])
            _, rec, loops = read_job(e, tag, float(r), False, b["plan"])
            for k, solver in ARMS.items():
                arm = k + "@" + r
                result[arm] = (
                    loops["spatial-" + solver],
                    self.join(
                        e,
                        seed,
                        arm,
                        rec,
                        dest / "linear.npz",
                        signed,
                        result["O"][1]["direct_sha256"],
                    ),
                )
        return result


def old_means(records):
    """Require agreement with E09s unrounded method means before any additional center."""
    old = {
        r["method"][3:]: r
        for r in read_rows(SUP / "analysis/method-means.csv.gz")
        if r["method"].startswith("MS/")
        and r["spp"] == "both"
        and r["reference"] == "mean"
        and r["training_seed"] == "mean"
    }
    result = {}
    for arm in OLD_SETTINGS:
        values = [r for r in records if r["key"] == arm and r["reference"] == "mean"]
        check(len(values) == 180, arm)
        result[arm] = {}
        for k in ("q", "rgb_rmse", "dim_rmse", "highlight_rmse", "raw_rgb_rmse"):
            x = fmean(r[k] for r in values)
            check(abs(x - float(old[arm][k])) < 1e-12, (arm, k, x, old[arm][k]))
            result[arm][k] = x
    return result
