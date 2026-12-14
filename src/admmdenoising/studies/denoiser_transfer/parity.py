"""Verify every deployed W and C, grid overlaps, E05 controls and paired image identity."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from admmdenoising.core.weights import shuffle_map

from .engine import Maps, array_hash, conditions, digest, weight
from .plan import (
    ART,
    AUDIT,
    CFG,
    DEV,
    PREV,
    PRIOR,
    REPORT,
    cases,
    load,
    read_json,
    require,
    sha256,
    verify_lock,
    write_json,
)
from .verify import read


def verify():
    """Check deployed maps and conditioning against the grid and reused E05 predictions."""
    lock = verify_lock()
    reg = read_json(REPORT / "method-registry.json")
    names = reg["aliases"]
    prior = read_json(PREV / "method-registry.json")
    for key, value in prior["aliases"].items():
        if key.startswith(("historical/", "e02/", "pool/")):
            assert names[key] == value
    jobs = {m["method"]: m for m in reg["methods"]}
    ids = {
        (r["case"], r["method"]): r["sha256"]
        for r in read(REPORT / "grid-cases.csv.gz")
        if r["method"] in jobs
    }
    count = Counter()
    by_model = Counter()
    for split, stage, old in [(DEV, "matched", "development"), (AUDIT, "locked", "audit")]:
        for e in cases(split):
            bundle, targets = load(e)
            y = digest(bundle["beauty"])
            maps = Maps(bundle)
            control = read_json(PRIOR / old / e["case"] / "record.json")
            old_rows = {r["method"]: r for r in control["results"]}
            expected = {}
            cells = {}
            for m in [*lock["supported"], "none"]:
                folder = ART / m / stage / e["case"]
                receipt = read_json(REPORT / "stages" / f"{m}-{stage}.json")
                require(folder / "receipt.json", receipt["records"][e["case"]])
                require(folder / "record.json", read_json(folder / "receipt.json")["sha256"])
                rec = read_json(folder / "record.json")
                assert rec["metadata"]["entry"] == e
                assert rec["target_sha256"] == {k: digest(t) for k, t in targets.items()}
                for r in rec["results"]:
                    key = r["method"]
                    assert key not in cells
                    cells[key] = r
                    assert (
                        r["input_digest"] == y
                        and array_hash(conditions(maps, r)[0]) == r["c_sha256"]
                    )
                    ident = r["solver"], r["rho"], r["permutation"], r["alpha"]
                    if ident not in expected:
                        w = weight(maps, r)
                        if w is not None and r["permutation"] and r["solver"] != "histogram":
                            donor = maps.weight(
                                "pooled" if r["solver"] == "pool-shuffled" else "firefly",
                                r["rho"],
                                0.9,
                            )
                            # The seeded arrangement and the donor histogram are
                            # separate invariants. A different permutation could
                            # still pass the sorted comparison.
                            np.testing.assert_array_equal(w, shuffle_map(donor, r["permutation"]))
                            np.testing.assert_array_equal(
                                np.sort(w, axis=None), np.sort(donor, axis=None)
                            )
                        expected[ident] = array_hash(w)
                    assert r["w_sha256"] == expected[ident]
                    if r["w_sha256"]:
                        assert abs(r["rho"] - r["w_mean"]) < 1e-6
                    if r["solver"] == "pool-shuffled":
                        count["shuffle_hashes"] += 1
                    count["locked_input_and_C_W"] += 1
                    if split == DEV and (e["case"], key) in ids:
                        assert r["prediction_sha256"] == ids.pop((e["case"], key)), key
                        count["grid_snapshot_matches"] += 1
                    if key in old_rows:
                        p = old_rows[key]
                        assert all(
                            p[q] == r[q]
                            for q in ("w_sha256", "c_sha256", "prediction_sha256", "input_digest")
                        )
                        for ref in ("A", "B", "mean"):
                            for field in (
                                "q",
                                "rgb_rmse",
                                "dim_rmse",
                                "dim_bias",
                                "highlight_rmse",
                                "highlight_bias",
                                "lost_highlights",
                            ):
                                assert p["scores"][ref][field] == r["scores"][ref][field]
                        count["e05_prediction_and_score_matches"] += 1
                        by_model[m] += 1
            assert set(cells) == set(jobs)
            for label, p in reg["pairs"].items():
                if p["kind"] not in ("matched", "fixed"):
                    continue
                sides = [cells[k] for k in p["candidate"] + p["baseline"]]
                if label.endswith("/guided-once"):
                    continue
                assert (
                    len(
                        {
                            (v["model"], v["conditioning"], v["c_sha256"], v["sigma_255"])
                            for v in sides
                        }
                    )
                    == 1
                )
                assert len({(v["rho"], v["step"]) for v in sides if v["step"] > 1}) == 1
                if label.endswith("/pooled-shuffle"):
                    assert [v["permutation"] for v in sides[1:]] == CFG["shuffles"]
                    count["matched_five_seed_groups"] += 1
            for k in (2, 3, 4, 8, 12):
                tag = f"guides/k{k}/"
                for w in ("scalar", "flat", "pooled"):
                    a, b = (cells[names[tag + m + "/" + w]] for m in ("oidn", "oidn-rgb"))
                    assert a["w_sha256"] == b["w_sha256"] and a["rho"] == b["rho"]
                    count["guide_matched_W"] += 1
            if count["locked_input_and_C_W"] % (30 * len(jobs)) == 0:
                print(dict(count), flush=True)
    assert not ids
    assert count["matched_five_seed_groups"] == 180 * (3 * len(lock["supported"]) + 4)
    assert count["locked_input_and_C_W"] == 180 * len(jobs)
    write_json(
        REPORT / "parity.json",
        dict(
            **count,
            e05_by_model=by_model,
            lock=sha256(REPORT / "lock.json"),
            code=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    verify()
