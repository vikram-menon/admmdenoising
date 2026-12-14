"""Lossless UTF-8 CSV export with immutable verified originals."""

import csv
import gzip
import io
from contextlib import ExitStack

from .data import REPORT, check, sha256


def table(name, rows):
    """Publish a full-precision CSV and return the digest of its stored bytes."""
    path = REPORT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    with ExitStack() as ctx:
        b = ctx.enter_context(tmp.open("wb"))
        if name.endswith(".gz"):
            # Omit the original filename and timestamp from the gzip header so an unchanged export
            # keeps the same checksum.
            b = ctx.enter_context(
                gzip.GzipFile(filename="", mode="wb", fileobj=b, mtime=0, compresslevel=5)
            )
        f = ctx.enter_context(io.TextIOWrapper(b, encoding="utf-8", newline=""))
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            check(row.keys() == set(writer.fieldnames), f"Inconsistent columns for {name}")
            writer.writerow(row)
        check(writer is not None, name)
    if path.exists():
        check(sha256(tmp) == sha256(path), f"Changed export {path}")
        tmp.unlink()
    else:
        tmp.replace(path)
    return sha256(path)
