"""Lossless UTF-8 CSV export with immutable verified originals."""

import csv
import gzip
import io
from contextlib import ExitStack

from .e09_data import REPORT, check, sha256


def table(name, rows):
    """Assemble the comparison table for E09 tables."""
    path = REPORT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    with ExitStack() as ctx:
        b = ctx.enter_context(tmp.open("wb"))
        if name.endswith(".gz"):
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
