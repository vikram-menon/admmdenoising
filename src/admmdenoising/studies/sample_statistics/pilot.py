"""Audit pilot E02 parity, archived arrays and projected local storage."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.studies.iteration_count.run import Trajectory
from admmdenoising.studies.pilot_checkpoints.run import (
    case_inventory,
    read_references,
    require_hash,
)

from .engine import digest
from .run import paths, read_case


def archive(plan):
    """Index the historical iteration-study scores needed for pilot parity."""
    path = Path(plan["config"]["e02_report"]) / "per-case.csv"
    require_hash(path, plan["e02_scores_sha256"])
    with path.open(newline="") as stream:
        return {
            (r["case"], r["method"], int(r["step"]), r["reference"]): float(r["rgb_rmse"])
            for r in csv.DictReader(stream)
            if r["solver"] in ("single", "scalar", "firefly")
        }


def comparison(plan, case, row, ref, error, previous):
    """Match a current control to its earlier prediction and compare measured error."""
    w = row["penalty"]
    model, _, rho, sigma = plan["estimators"]["settings"][row["setting"]]
    if w == "direct":
        job = Trajectory(model, sigma, "single")
    elif w in ("scalar", "firefly"):
        job = Trajectory(model, sigma, w, rho, 0.9 if w == "firefly" else 0.0)
    else:
        return None
    # Compare only matching trajectory prefixes and scoring targets. A correct image can have
    # different errors against A and B.
    k = (case, job.key, row["step"], ref)
    if k not in previous:
        return None
    delta = abs(error - previous[k])
    if delta > plan["config"]["archive_rmse_atol"]:
        raise ValueError((k, error, previous[k], delta))
    return delta


def main():
    """Check pilot case receipts, historical agreement and projected storage."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    art, rep = paths(args.run_id)
    plan = read_json(rep / "run.json")
    prev = archive(plan)
    diff, sizes, parity, receipts, counts = [], [], [], {}, {}
    for case, entry in case_inventory(Path(plan["config"]["legacy_root"])):
        if case.key not in plan["config"]["smoke_cases"]:
            continue
        folder = art / "estimators" / case.key
        rec = read_case(folder)
        assert rec["metadata"]["run_sha256"] == sha256(rep / "run.json")
        sizes.append(rec["bytes"])
        parity.extend(rec["parity"])
        refs = read_references(case)
        with np.load(folder / "arrays.npz") as z:
            assert set(z.files) == set(rec["aliases"].values())
            for name in z.files:
                value = z[name]
                assert np.isfinite(value).all() and digest(value)[:24] == name
            for r in rec["rows"]:
                if r["section"] != "estimators" or r["penalty"] not in (
                    "direct",
                    "scalar",
                    "firefly",
                ):
                    continue
                image = z[r["pid"]].astype(float)
                for ref, t in refs.items():
                    delta = comparison(
                        plan, case.key, r, ref, np.sqrt(((image - t) ** 2).mean()), prev
                    )
                    if delta is not None:
                        counts[r["control"]] = counts.get(r["control"], 0) + 1
                        diff.append(delta)
        receipts[case.key] = sha256(folder / "receipt.json")
    assert (
        len(sizes) == 2
        and len(parity) == 36
        and min(counts[k] for k in ("direct", "scalar", "firefly")) == 54
    )
    # Upper bound with space for a second copy of each legacy case for the oracle and extra reports.
    free = shutil.disk_usage(".").free
    budget = max(sizes) * 42 + 3 * 2**30
    assert free > budget
    result = dict(
        passed=True,
        run_sha256=sha256(rep / "run.json"),
        pilot_receipts=receipts,
        pilot_bytes=sizes,
        estimated_bytes_including_reports=budget,
        disk_free_before_scale=free,
        e02_counts=counts,
        e02_max_abs_rmse=float(max(diff)),
        original_solver=parity,
        solver_max_rms=max(p["rms"] for p in parity),
        source_sha256=sha256(Path(__file__)),
    )
    path = rep / "pilot.json"
    if path.exists():
        old = read_json(path)
        result["disk_free_before_scale"] = old["disk_free_before_scale"]
        assert old == result
    else:
        write_json(path, result)
    print({k: v for k, v in result.items() if k != "original_solver"})


if __name__ == "__main__":
    main()
