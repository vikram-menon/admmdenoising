"""Offline entry point for the submitted experiments. Run from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
RESULTS_DIGEST = "63b9f9b8662978adf14691c144871fbcc908ec30749dca91a92a58139faedc74"
ASSETS_DIGEST = "53c03a0bd9802577d68107f430ce0c4d89b15887fb88574bd9eb42b61436f94f"


def verify(root, digest=ASSETS_DIGEST):
    """Check all extracted file hashes without importing any model or rendering libraries."""
    path = root / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Extract both archives as described in README.md.")
    manifest = path.read_bytes()
    # Check the manifest itself first. A shortened list could otherwise pass every file check.
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise SystemExit(f"Unexpected archive manifest at {path}.")
    expected = json.loads(manifest)
    failures = []
    for name, digest in expected.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            failures.append(name)
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                failures.append(name)
    if not expected or failures:
        raise SystemExit(f"Invalid archive. Check {failures[:10]}")
    print(f"Verified {len(expected)} files in {root}.")


def main():
    """Route lightweight verification separately from optional fresh inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "report", "run", "list", "train", "render"])
    parser.add_argument("experiment", nargs="?", default="E10")
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--limit", type=int, help="Restrict execution to the first N observations per split"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.json"))
    parser.add_argument("--model", help="Run one model from the study")
    parser.add_argument("--seed", type=int, choices=[62026, 62027, 62028])
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification checks require Python without -O.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "verify":
        verify(args.assets)
        return verify(EVIDENCE, RESULTS_DIGEST)
    config = json.loads(args.config.read_text())
    if args.action == "list":
        for key, study in config["experiments"].items():
            print(study.get("name", key), study["title"], "(Section " + study["section"] + ")")
        return
    # Accept both the paper topic and the ID printed in the downloaded records.
    name = args.experiment.lower().replace("-", "_")
    key = next(
        (k for k, study in config["experiments"].items() if study.get("name") == name),
        args.experiment.upper(),
    )
    if key not in config["experiments"]:
        parser.error("Use list to see valid study names.")
    if args.model and args.model not in config["experiments"][key]["models"]:
        parser.error("Unknown model for this study")
    out = args.output or Path("runs") / (
        config["experiments"][key].get("name", key) if args.action == "run" else args.action
    )
    if args.dry_run:
        print(
            json.dumps(
                config["experiments"][key] if args.action == "run" else args.action, indent=2
            )
        )
        print("Read from", args.assets.resolve(), "Write to", out.resolve())
        return
    if not (args.assets / "manifest.json").is_file():
        parser.error("Extract the ZIP under assets/ or set --assets.")
    if args.action == "report":
        verify(EVIDENCE, RESULTS_DIGEST)
    if out.resolve().is_relative_to(EVIDENCE):
        parser.error("Choose an output directory outside the results archive.")
    if out.resolve().is_relative_to(args.assets.resolve()):
        parser.error("Choose an output directory outside the extracted assets.")
    if out.exists():
        parser.error("Output exists. Choose a new --output directory.")
    out.mkdir(parents=True)
    if args.action == "report":
        from . import figures, tables

        figures.render(args.assets, out / "paper_figures")
        tables.export(args.assets, out / "paper_tables")
    else:
        from . import reproduce

        reproduce.execute(args, config, key, out)
    print("Wrote", out.resolve())


if __name__ == "__main__":
    main()
