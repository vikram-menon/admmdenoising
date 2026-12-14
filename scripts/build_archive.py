"""Build the course archive from existing render bundles and trained states."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


def selected_files():
    """Select only numerical data, meshes, weights and the predictions used in the paper."""
    data = Path("data/renders")
    paths = {p for p in data.rglob("*") if p.suffix in {".json", ".npz", ".glb", ".ply", ".png"}}
    assert sum(p.suffix == ".npz" for p in paths) == 856
    records = Path("evidence/report/followups")
    checkpoints = json.loads(next((records / "E09").glob("*/model-registry.json")).read_text())[
        "models"
    ]
    paths.update(Path(entry["checkpoint"]) for entry in checkpoints)
    cfg = json.loads(Path("configs/protocols/pilot_checkpoints.json").read_text())
    paths.update(map(Path, cfg["full_frame"].values()))
    paths.add(Path(cfg["published"]))
    base = Path("artifacts/training/followups")
    paths.update([base / "E06/drunet_color.pth", Path("artifacts/training/local-cpu/latest.pt")])
    e10, e11, e12 = [next((base / e).glob("*/test-v2")) for e in ("E10", "E11", "E12")]
    predictions = set((e10 / "core").glob("*/*/linear.npz"))
    assert len(predictions) == 120
    with next((records / "E10").glob("*/test-v2/crops.csv")).open() as f:
        for row in csv.DictReader(f):
            if row["contrast"] == "primary":
                predictions.add(e10 / "optix" / row["case"] / "linear.npz")
    with next((records / "E12").glob("*/test-v2/crop-selection.csv")).open() as f:
        for row in csv.DictReader(f):
            if row["contrast"] == "spatial/P/shift-64-64":
                predictions.update(
                    [e11 / row["case"] / "linear.npz", e12 / "C" / row["case"] / "linear.npz"]
                )
    assert len(predictions) == 128
    return sorted(paths | predictions)


def build(destination):
    """Write a new ZIP64 file and both member and archive checksums."""
    destination = Path(destination)
    records = {}
    with next(Path("evidence/report/followups/E05").glob("*/checksums.csv")).open() as f:
        expected = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    with ZipFile(destination, "x", allowZip64=True) as bundle:
        for p in selected_files():
            name = p.as_posix()
            data = p.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if name in expected and expected[name] != digest:
                raise ValueError(name)
            records[name] = digest
            bundle.writestr(
                name,
                data,
                compress_type=ZIP_DEFLATED
                if p.suffix in (".json", ".pt", ".pth", ".ply") or name.endswith("linear.npz")
                else ZIP_STORED,
                compresslevel=1,
            )
        # Checking individual hashes cannot reveal omitted
        # renders. Require coverage before writing the manifest.
        if expected.keys() - records.keys():
            raise ValueError("Missing E05 files")
        bundle.writestr("manifest.json", json.dumps(records, indent=2))
    with destination.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with destination.with_suffix(".sha256").open("x") as out:
        print(digest, destination.name, file=out)
    print(destination.stat().st_size, digest, len(records), flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
