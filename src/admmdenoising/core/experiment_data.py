"""Read only the declared experiment split from the Part 1 dataset."""

import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path):
    """Stream the file through SHA-256 so large checkpoints need no second copy in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    """Decode a UTF-8 experiment record."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    """Serialize the experiment record as readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def save_images(path, **images):
    """Store named image arrays together for later scoring."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **images)
    pending.replace(path)


@dataclass(frozen=True)
class RenderCase:
    """Pair one noisy render with the independent references for its layout."""

    layout: str
    family: str
    spp: int
    repeat: int
    input_record: dict
    input_path: Path
    reference_path: Path
    second_reference_path: Path
    render_seconds: float

    @property
    def key(self):
        """Identify a repeated observation independently of its filesystem root."""
        return f"{self.layout}/{self.spp:02d}spp-r{self.repeat}"

    def observation(self):
        """Load only the noisy samples and their render channels."""
        with np.load(self.input_path, allow_pickle=False) as data:
            return dict(data)

    def reference(self):
        """Read the linear RGB beauty channel of the selected reference."""
        with np.load(self.reference_path, allow_pickle=False) as data:
            return data["beauty"]


def cases(root, split):
    """Validate bundle hashes and yield one case per sample count and repeat in this split."""
    if split not in {"development", "training", "heldout"}:
        raise ValueError(f"Unknown split {split}")
    selected = [row for row in read_json(root / "dataset.json")["layouts"] if row["split"] == split]
    for row in sorted(selected, key=lambda item: item["id"]):
        path = root / row["manifest"]
        manifest = read_json(path)
        if manifest["settings"]["layout"]["split"] != split:
            raise ValueError(f"Layout split disagrees with the index: {path}")
        records = manifest["records"]
        for record in records:
            bundle = path.parent / record["file"]
            if sha256(bundle) != record["sha256"]:
                raise ValueError(f"Unexpected bundle hash: {bundle}")
        references = {
            r["identity"]["repeat"]: path.parent / r["file"]
            for r in records
            if r["identity"]["kind"] == "reference"
        }
        inputs = {
            (r["identity"]["spp"], r["identity"]["repeat"]): r
            for r in records
            if r["identity"]["kind"] == "input"
        }
        # Missing repeats would give some scenes less influence in the paired averages.
        if set(references) != {1, 2} or set(inputs) != {(s, r) for s in (8, 32) for r in (1, 2, 3)}:
            raise ValueError(f"Incomplete layout: {path}")
        for (spp, repeat), record in sorted(inputs.items()):
            yield RenderCase(
                row["id"],
                row["family"],
                spp,
                repeat,
                record,
                path.parent / record["file"],
                references[1],
                references[2],
                record["seconds"],
            )


def git(*args):
    """Read a Git command's output without its trailing newline."""
    return subprocess.check_output(["git", *args], text=True).strip()


def now():
    """Timestamp this record in UTC using ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def unpack(path):
    """Separate the JSON timing record from its associated prediction arrays."""
    with np.load(path, allow_pickle=False) as f:
        record = json.loads(f["record"].tobytes())
        images = {k: f[k] for k in f.files if k != "record"}
    return record, images


def read_table(path):
    """Read recorded CSV fields as strings to preserve original precision."""
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))
