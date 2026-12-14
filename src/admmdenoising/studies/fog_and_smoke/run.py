"""E14 offline run controller. Invoke with python -m admmdenoising.studies.fog_and_smoke.run ACTION RUN."""

import argparse
import gzip
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import cv2

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as d

from .metrics import ARMS, PAIRS, score_frame
from .source import CONFIG, SPLITS, Archives, C, protocol

BASE = Path("report/followups/E14")
LOCAL = Path("artifacts/training/followups/E14")
SCORING = [CONFIG, *(source_file(f"e14{s}.py") for s in ("", "_source", "_metrics"))]
ENV = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def packages():
    """Record the numerical and imaging package versions used for replay."""
    return {k: md.version(k) for k in ("numpy", "scipy", "opencv-python", "Pillow", "torch")}


def write_bytes(p, data):
    """Create the parent directory and store the serialized block."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(p)


def usage(p):
    """Measure on-disk usage across all files under this run."""
    return sum(v.stat().st_size for v in p.rglob("*") if v.is_file())


def progress(run, stage, n, seconds=0, processed=0, **info):
    """Estimate remaining work from processed cases and elapsed time."""
    now = datetime.now(timezone.utc)
    t = (now - datetime.fromisoformat(run["started"])).total_seconds()
    # The two splits contain 120 cases each. Until the first measured batch, estimate work from the
    # initial time allowance.
    remaining = (240 - n) * seconds / processed if processed else max(0, 30 * 60 - t)
    finish = now + timedelta(seconds=remaining + 60 * C["verification_reserve_minutes"])
    name = run["run"]
    result = dict(
        utc=now.isoformat(),
        stage=stage,
        elapsed_s=round(t, 2),
        cases=n,
        archived=3 * n,
        expected=720,
        new_per_min=0,
        archive_per_min=round(180 * processed / seconds, 2) if seconds else 0,
        used_bytes=usage(BASE / name) + usage(LOCAL / name),
        free_bytes=shutil.disk_usage(".").free,
        estimated_finish_with_reserve=finish.isoformat(),
        **info,
    )
    print(json.dumps(result), flush=True)
    return result


def initialize(name, src, started):
    """Reserve a new run name and record the approved source inventory."""
    folder = BASE / name
    assert not (folder / "run.json").exists() and not (LOCAL / name).exists()
    revision = d.git("rev-parse", "HEAD")
    files = (
        SCORING
        + list(Path("tests/studies/fog_and_smoke").glob("test_*.py"))
        + list(Path(__file__).parent.glob("*.py"))
    )
    limits = {k: os.environ[k] for k in ENV}
    job = dict(
        run=name,
        config=C,
        started=started,
        frozen=d.now(),
        command=sys.orig_argv,
        revision=revision,
        branch=d.git("branch", "--show-current"),
        source_hashes=d.hashes(SCORING),
        dirty_source_hashes=d.hashes(files),
        protocol=protocol(),
        packages=packages(),
        python=sys.version,
        executable=sys.executable,
        cpu=platform.processor(),
        platform=platform.platform(),
        workers=1,
        limits=limits,
        opencv_threads=cv2.getNumThreads(),
        inputs=src.identity(),
        actions="pilot, score, analyze, verify, seal, check. Only pilot and score write scored blocks.",
        blocks="One paired O/S/F block per case including mean/A/B. Pilot retained once. No new arrays.",
        display="E08 Reinhard and sRGB with valid Gaussian 11x11 SSIM",
        expected_per_split=dict(
            parents=20,
            surfaces=18,
            volume_cases=12,
            cases=120,
            archived=360,
            per_arm=120,
            per_arm_reference_scores=360,
            paired=1080,
            predictions_new=0,
        ),
        reference_exception="E10 and E05 pin emitter-theater on audit-v2 to 16384 spp per reference.",
    )
    d.write(folder / "run-sha256.json", {"run.json": d.write(folder / "run.json", job)})
    d.write(folder / "failures.json", [])
    d.write(folder / "start.json", progress(job, "init", 0))
    print("Frozen", name, d.sha256(folder / "run.json"))


def resume(folder, src):
    """Reject mismatched configuration or source evidence before continuing."""
    p = folder / "run.json"
    d.check(p, d.read(folder / "run-sha256.json")["run.json"])
    job = d.read(p)
    assert job["run"] == folder.name and job["config"] == C
    assert job["protocol"] == protocol() and job["source_hashes"] == d.hashes(SCORING)
    d.checked(job["dirty_source_hashes"])
    assert job["inputs"] == src.identity() and job["packages"] == packages()
    assert job["python"] == sys.version and job["limits"] == {k: os.environ[k] for k in ENV}
    return job


def paths(name, e):
    """Pair each observation's compressed result with its completion receipt."""
    stem = LOCAL / name / e["split"] / e["case"]
    return stem.with_suffix(".json.gz"), stem.with_suffix(".receipt.json")


def read_block(job, e, src):
    """Validate a saved block against both the run and the archived inputs."""
    archive, receipt = paths(job["run"], e)
    rec = d.read(receipt)
    assert rec["run_sha256"] == d.sha256(BASE / job["run"] / "run.json") and rec["case"] == e
    assert rec["source"] == src.receipts[e["split"]][e["case"]]
    d.check(archive, rec["sha256"])
    block = json.loads(gzip.decompress(archive.read_bytes()))
    assert len(block["regions"]) == 45 and len(block["pairs"]) == 9
    assert {(r["reference"], r["arm"]) for r in block["scores"]} == {
        (ref, a) for ref in C["references"] for a in ARMS
    }
    src.check_scores(e, block)
    return block


def score(job, src, pilot):
    """Score the pilot subset or resume the full set of verified observations."""
    folder = BASE / job["run"]
    selected = [
        e
        for s in SPLITS
        for e in src.cases
        if e["split"] == s and e["repeat"] == 1 and e["parent"] == src.readers[s].cases[0]["parent"]
    ]
    assert len(selected) == 4
    start = perf_counter()
    events = []
    done = reused = 0
    if not pilot:
        d.checked(d.read(folder / "pilot.json")["receipts"])
    for e in selected if pilot else src.cases:
        archive, receipt = paths(job["run"], e)
        if receipt.exists():
            read_block(job, e, src)
            reused += 1
        else:
            t0 = perf_counter()
            y, images, targets, fire, rse, _ = src.load(e)
            block = score_frame(y, images, targets, fire, rse, C["diagnostics"])
            src.check_scores(e, block)
            raw = gzip.compress(
                json.dumps(block, separators=(",", ":"), allow_nan=False).encode(),
                compresslevel=5,
                mtime=0,
            )
            write_bytes(archive, raw)
            d.write(
                receipt,
                dict(
                    case=e,
                    source=src.receipts[e["split"]][e["case"]],
                    run_sha256=d.sha256(folder / "run.json"),
                    sha256=d.sha256(archive),
                    utc=d.now(),
                    seconds=perf_counter() - t0,
                    archive_reads=3,
                    scores=9,
                ),
            )
            read_block(job, e, src)
        done += 1
        if pilot or done % 24 == 0:
            events.append(
                progress(
                    job,
                    "pilot" if pilot else e["split"],
                    done,
                    perf_counter() - start,
                    done - reused,
                    cached_cases=reused,
                    last_case=e["case"],
                )
            )
    evidence = d.hashes([paths(job["run"], e)[1] for e in (selected if pilot else src.cases)])
    dest = folder / ("pilot.json" if pilot else "blocks.json")
    if dest.exists():
        assert d.read(dest)["receipts"] == evidence
    else:
        d.write(
            dest,
            dict(
                receipts=evidence,
                events=events,
                elapsed_s=perf_counter() - start,
                command=sys.orig_argv,
                completed=done,
                reused=reused,
            ),
        )


def main():
    """Route run actions through the same source and completion checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["init", "pilot", "score", "analyze", "verify", "seal", "check"]
    )
    parser.add_argument("run")
    parser.add_argument("--started", default=d.now())
    args = parser.parse_args()
    assert __debug__ and re.fullmatch(r"e14-\d{8}-\d{6}", args.run)
    cv2.setNumThreads(1)
    assert all(os.environ[k] == "1" for k in ENV) and cv2.getNumThreads() == 1
    assert list(ARMS) == list(C["arms"]) and list(PAIRS) == C["contrasts"]
    folder = BASE / args.run
    stage = args.action
    try:
        src = Archives()
        if stage == "init":
            initialize(args.run, src, args.started)
            return
        job = resume(folder, src)
        if stage in ("pilot", "score"):
            score(job, src, stage == "pilot")
            return
        d.checked(d.read(folder / "blocks.json")["receipts"])
        if stage == "analyze":
            from .tables import analyze

            analyze(folder, job, src)
        else:
            from .verify import validate

            validate(stage, folder, job, src)
    except Exception:
        failure = folder / "failures.json"
        if failure.exists() and not (folder / "closeout.json").exists():
            d.write(
                failure,
                d.read(failure)
                + [dict(utc=d.now(), command=sys.orig_argv, error=traceback.format_exc())],
                replace=True,
            )
        raise


if __name__ == "__main__":
    main()
