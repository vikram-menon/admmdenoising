"""Explicit pre-scoring erratum. Preserve every initial manifest and reject partial blocks."""

import shutil
from pathlib import Path

from admmdenoising.paths import source_file

from .plan import (
    OUT,
    C,
    checkpoint,
    immutable,
    now,
    read_json,
    require,
    sha256,
    write_json,
)


def corrected_draws(original):
    """Replace high-budget native seed lists while preserving every other draw."""
    from copy import deepcopy

    draws = deepcopy(original)
    next_seed = 22000000
    for pid in C["parents"]:
        for spp in (64, 128, 256):
            for r in C["repeats"]:
                row = draws[pid][f"{spp}-{r}"]
                # Each native render contributes 32 samples. Longer acquisitions need multiple
                # distinct seeds to avoid repeating the same rays.
                n = spp // 32
                row["native"] = list(range(next_seed, next_seed + n))
                next_seed += n
    all_native = [s for p in draws.values() for a in p.values() for s in a["native"]]
    assert len(all_native) == len(set(all_native)) == 480
    assert all((20000000 <= s < 20000270 or 22000000 <= s < 22000420) for s in all_native)
    return draws


def correct():
    """Record the sampling correction and its predecessor before scoring starts."""
    lock = OUT / "execution-plan.json"
    key = OUT / "execution-plan-sha256.json"
    old = OUT / "attempts"
    assert not list((OUT / "receipts").glob("*.json")) and not (OUT / "quality.csv").exists()
    require(lock, "32dcc0a98c108a449901a4b6c15b71b78ef87896dfa96a4ad451f5af8edfb984")
    for p in [lock, key]:
        assert not (old / p.name).exists()
        shutil.copyfile(p, old / p.name)
    probe = read_json(old / "reduction.json")
    assert probe["False-64"]["beauty"]["rms"] > 0
    assert all(probe[f"{g}-{s}"]["beauty"]["rms"] == 0 for g in (True, False) for s in (8, 16, 32))
    plan = read_json(lock)
    plan["seeds"] = corrected_draws(plan["seeds"])
    plan["config"]["native_batch_max"] = 32
    plan.update(
        utc=now(),
        resource_check=checkpoint(),
        worker_sha256=sha256(source_file("e07_worker.py")),
        supersedes=sha256(old / lock.name),
        reason="Pre-score correction after a failed raw 64 repetition. "
        "Four probes found non-bitwise reduction at 64, exact at 8/16/32. Preserve strict input "
        "identity. Use native 32-spp batches with disjoint seeds for 64/128/256 and FP64 accumulation. "
        "All low-spp draws and methods unchanged. Restart the entire incomplete first block.",
        per_block=plan["per_block"].replace("64 spp maximum", "32 spp maximum"),
    )
    for path in (
        source_file("e07_worker.py"),
        source_file("e07_blocks.py"),
        Path(__file__),
        old / "reduction.json",
        Path("scripts/e07_repeat_probe.py"),
    ):
        plan["files"][path.resolve().relative_to(Path.cwd()).as_posix()] = sha256(path)
    write_json(lock, plan)
    write_json(key, dict(sha256=sha256(lock), verified=now()))
    print("Corrected plan", sha256(lock), checkpoint())


if __name__ == "__main__":
    correct()
