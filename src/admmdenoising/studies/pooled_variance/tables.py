"""Lossless storage for E05 report tables exceeding 90 MiB. Local CSVs remain available."""

import argparse
import gzip
import hashlib
import shutil
from pathlib import Path

from .data import REPORT, read_json, sha256, write_json


def checksum(stream):
    """Digest a table stream incrementally to avoid loading it into memory."""
    h = hashlib.sha256()
    while chunk := stream.read(1024**2):
        h.update(chunk)
    return h.hexdigest()


def pack():
    """Compress large report tables while preserving the original CSV digests."""
    coverage = read_json(REPORT / "coverage.json")
    registry = {}
    for name, digest in coverage["hashes"].items():
        path = REPORT / name
        if path.suffix != ".csv" or path.stat().st_size <= 90 * 1024**2:
            continue
        assert path.name == name and sha256(path) == digest
        dest = REPORT / (name + ".gz")
        tmp = REPORT / (name + ".pending.gz")
        with path.open("rb") as src, tmp.open("wb") as output:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=output, mtime=0, compresslevel=6
            ) as compressed:
                shutil.copyfileobj(src, compressed, length=1024**2)
        # Verify the bytes after decompression against the
        # original CSV before publishing the compressed copy.
        with gzip.open(tmp, "rb") as f:
            assert checksum(f) == digest
        tmp.replace(dest)
        registry[name] = dict(
            csv_sha256=digest,
            compressed_sha256=sha256(dest),
            bytes=path.stat().st_size,
            compressed_bytes=dest.stat().st_size,
        )
    write_json(REPORT / "compressed.json", registry)
    if registry:
        ignore = REPORT / ".gitignore"
        comment = "# Local expansions of verified E05 .csv.gz reports"
        assert not ignore.exists() or ignore.read_text().startswith(comment)
        pending = REPORT / ".gitignore.pending"
        pending.write_text(
            comment + "\n" + "".join("/" + n + "\n" for n in sorted(registry)),
            encoding="ascii",
            newline="\n",
        )
        pending.replace(ignore)
    print(registry)


def restore():
    """Recover each indexed CSV and check its uncompressed bytes against the ledger."""
    coverage = read_json(REPORT / "coverage.json")
    for name, item in read_json(REPORT / "compressed.json").items():
        assert name == Path(name).name and name.endswith(".csv")
        assert coverage["hashes"][name] == item["csv_sha256"]
        src = REPORT / (name + ".gz")
        assert sha256(src) == item["compressed_sha256"]
        path = REPORT / name
        if not path.exists():
            temp = REPORT / (name + ".restore")
            with gzip.open(src, "rb") as f, temp.open("wb") as g:
                shutil.copyfileobj(f, g, length=1024**2)
            assert sha256(temp) == item["csv_sha256"]
            temp.replace(path)
        assert sha256(path) == item["csv_sha256"]
        print(name, "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "restore"])
    args = parser.parse_args()
    (pack if args.action == "pack" else restore)()
