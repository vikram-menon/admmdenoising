"""Make an allowlisted training-only payload. No evaluation inputs or CLI state."""

import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from admmdenoising.paths import source_file

from .data import (
    ART,
    CORPUS,
    REPORT,
    RUN,
    WEIGHTS,
    budget,
    check,
    entries,
    immutable,
    read_json,
    sha256,
    stage,
    verify,
)

PACK = ART / "upload"


def pack(item):
    """Pack one allowlisted group of files and record its archive digest and size."""
    name, members = item
    dest = PACK / name
    tmp = dest.with_suffix(".pending")
    if not dest.exists():
        with tarfile.open(tmp, "w:gz", compresslevel=2) as t:
            for path, alias in members:
                check(path.is_file() and not path.is_symlink(), path)
                t.add(path, arcname=alias, recursive=False)
        tmp.replace(dest)
    with tarfile.open(dest) as t:
        check(t.getnames() == [a for _, a in members], name)
    return dict(name=name, sha256=sha256(dest), bytes=dest.stat().st_size, members=len(members))


def prepare():
    """Build the worker payload from verified training examples and their metadata."""
    train = entries("train-v2")
    plan = stage("pack", [source_file("e09_packages.py")], corpus=sha256(REPORT / "corpus.json"))
    verify(CORPUS / "corpus.json", sha256(REPORT / "corpus.json"))
    m = read_json(CORPUS / "corpus.json")
    check(
        m["split"] == "train-v2"
        and m["run_sha256"] == sha256(RUN)
        and train == [r["entry"] for r in m["inputs"]],
        "Training membership",
    )
    PACK.mkdir(exist_ok=True)
    groups = {}
    for r in m["inputs"]:
        e = r["entry"]
        group = groups.setdefault(e["parent"], [])
        values = {}
        for k in ("y", "3", "7", "C"):
            a = r["arrays"][k]
            check(a["file"] == e["case"] + "/" + k + ".npy", a)
            f = CORPUS / a["file"]
            verify(f, a["sha256"])
            values[k] = np.load(f, allow_pickle=False)
            v = values[k]
            check(
                v.dtype == np.float32
                and v.shape == ((256, 256) if k == "C" else (256, 256, 3))
                and np.isfinite(v).all(),
                f,
            )
            group.append((f, a["file"]))
        check(
            values["C"].min() > 0
            and values["C"].max() <= 75 / 255
            and not np.array_equal(values["3"], values["7"]),
            e,
        )
    # Each layout contributes six observations with four arrays apiece. All six observations share
    # a single high-sample target.
    for p, g in groups.items():
        t = m["targets"][p]
        check(len(g) == 24 and t["file"] == p + "/target.npy", p)
        verify(CORPUS / t["file"], t["sha256"])
        g.append((CORPUS / t["file"], t["file"]))
    check(len(groups) == 40, "Parent count")
    items = [
        ("e09-meta.tgz", [(CORPUS / "corpus.json", "corpus.json"), (WEIGHTS, "ffdnet_color.pth")])
    ]
    batches = list(groups.values())
    for i in range(0, len(batches), 2):
        items.append((f"e09-{i // 2:02d}.tgz", batches[i] + batches[i + 1]))
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(pack, items))
    total = sum(f["bytes"] for f in files)
    immutable(REPORT / "packages.json", dict(plan=plan, files=files, bytes=total))
    print(len(items), total, budget())


if __name__ == "__main__":
    prepare()
