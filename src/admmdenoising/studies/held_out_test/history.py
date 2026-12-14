"""Read prior experiment ledgers to check split isolation and deduplicate shared parent coverage."""

from collections import Counter

from .data import (
    AUDIT,
    DEV,
    E09_RECORDS,
    REP,
    TEST,
    V5,
    V6,
    V7,
    V8,
    read,
    rows,
    run,
    sha256,
    state,
    write,
)


def audit():
    """Reconcile previously exposed scene IDs with the declared development, audit and test sets."""
    index = {e["parent"]: e["split"] for e in run()["cases"]}
    expected = {s: {p for p, t in index.items() if t == s} for s in (DEV, AUDIT, TEST)}
    cpu = V7.parent / "cpu_rendering_cost"
    extra = E09_RECORDS.parent / "e09s-20261212"
    # Check exposure by parent across earlier studies. A new render seed does not turn a previously
    # used scene into an unseen scene.
    files = [(v / "grid-cases.csv.gz", {DEV}) for v in (V5, V6)]
    files.extend((v / "per-case.csv.gz", {DEV, AUDIT}) for v in (V5, V6))
    files.extend(
        [
            (V7 / "per-case.csv", {AUDIT}),
            (cpu / "per-case.csv", {AUDIT}),
            (V8 / "per-case.csv.gz", {AUDIT}),
            (E09_RECORDS / "per-case.csv.gz", {DEV}),
        ]
    )
    files.extend(
        (extra / t / "per-case.csv.gz", {DEV}) for t in ("0.125", "0.5", "0.75", "shuffle")
    )
    registered = {
        m["checkpoint_sha256"] for m in read(E09_RECORDS / "model-registry.json")["models"]
    }
    union = set()
    evidence = {}
    for path, allow in files:
        cnt = Counter()
        ids = set()
        fits = set()
        for r in rows(path):
            p = r["parent"] if "parent" in r else r["case"].split("/")[0]
            s = index[p]
            assert s in allow and r.get("split", s) == s
            ids.add(p)
            cnt[s] += 1
            if extra in path.parents:
                assert r["checkpoint"] in registered
                fits.add(r["checkpoint"])
        assert set(cnt) == allow
        wanted = set().union(*(expected[s] for s in allow))
        if path.parent in (cpu, V7):
            assert ids == set(read(V7 / "execution-plan.json")["config"]["parents"])
        else:
            assert ids == wanted
        if path.parent.name in ("0.125", "0.5", "0.75"):
            assert fits == registered
        evidence[path.as_posix()] = dict(
            sha256=sha256(path), parents=sorted(ids), rows=dict(cnt), reused_pairs=len(fits)
        )
        union.update(ids)
    assert union == expected[DEV] | expected[AUDIT] and union.isdisjoint(expected[TEST])
    out = dict(
        checked=evidence,
        score_and_grid_rows=sum(sum(v["rows"].values()) for v in evidence.values()),
        distinct_eval_parents=len(union),
        development=len(expected[DEV]),
        audit=len(expected[AUDIT]),
        training=40,
        reserved=20,
        prior_test_rows=0,
        coarse_footprint_matches=read(V5 / "parent-checks.json")["occupancy_matches"],
        scope="Saved E05–E09 ledgers and both supplements, including the E05/E06 development grids. No prior test score or use in model selection found. Integrity QA alone is not a method evaluation.",
    )
    write(REP / "split-history.json", out)
    print(out["score_and_grid_rows"], len(evidence), len(union), state())


if __name__ == "__main__":
    audit()
