"""Locate files referenced by name in experiment manifests and checksum records."""

from functools import cache
from pathlib import Path

# The archived digests use the flat filenames from the original runs.
_STUDIES = {
    "e01": "pilot_checkpoints",
    "e02": "iteration_count",
    "e03": "sample_statistics",
    "e04": "input_preprocessing",
    "e05": "pooled_variance",
    "e06": "denoiser_transfer",
    "e07": "rendering_cost",
    "e08": "bright_dark_errors",
    "e09": "intermediate_training",
    "e10": "held_out_test",
    "e11": "trained_penalties",
    "e12": "spatial_placement",
    "e13": "penalty_tuning",
    "e14": "fog_and_smoke",
}


def _study_path(root: Path, filename: str) -> Path | None:
    """Translate an archived study filename to the corresponding module or test."""
    test = filename.startswith("test_")
    stem = Path(filename).stem.removeprefix("test_").removeprefix("followup_")
    study = _STUDIES.get(stem[:3])
    if study is None:
        return None
    module = stem[3:].removeprefix("_")
    # The supplementary E09 run shares the training study directory under a sweep prefix.
    if stem.startswith("e09s"):
        module = "sweep" + module[1:]
    if module == "bm":
        module = "bm3d"
    name = "test_" + (module or study) if test else module or "run"
    return root / "studies" / study / (name + ".py")


@cache
def _lookup(root: Path, filename: str) -> Path:
    """Resolve an unambiguous Python filename without executing experiment modules."""
    if Path(filename).name != filename or not filename.endswith(".py"):
        raise ValueError(f"Expected a Python filename, got {filename!r}")
    study_path = _study_path(root, filename)
    if study_path and study_path.is_file():
        return study_path
    matches = [p for p in root.rglob("*.py") if p.name == filename]
    if not matches:
        raise FileNotFoundError(root / filename)
    if len(matches) != 1:
        raise ValueError(f"Ambiguous filename {filename!r} under {root}")
    return matches[0]


def source_file(filename: str) -> Path:
    """Find a module named by an experiment when recording its source digest."""
    return _lookup(Path("src/admmdenoising"), filename)


def test_file(filename: str) -> Path:
    """Find a test named by a historical verification record."""
    return _lookup(Path("tests"), filename)


# Prediction bundles and checksum records identify runs by the original directory name.
_RUN_IDS = {
    "iteration_count": "e02-20261211-directml",
    "sample_statistics": "e03-20261211-directml",
    "pooled_variance": "e05-20261211-v2",
    "denoiser_transfer": "e06-20261212-transfer",
    "cpu_rendering_cost": "e07cpu-20261212-local",
    "rendering_cost": "e07-20261212-t4",
    "intermediate_training": "e09-20261212-paired",
    "held_out_test": "e10-20261212-locked",
    "bright_dark_errors": "e08-20261212-audit",
}


def archive_run_id(records: Path) -> str:
    """Return the run ID used by the archive for a paper study directory."""
    return _RUN_IDS[records.name]


def recorded_file(path: Path) -> Path:
    """Find a pinned input in the repository or the extracted evidence without changing its digest."""
    if path.parent == Path("src/admmdenoising"):
        return source_file(path.name)
    if path.is_relative_to("report/followups"):
        for study, run_id in _RUN_IDS.items():
            if path.parts[3:4] == (run_id,):
                record = Path("results/records", study, *path.parts[4:])
                if record.is_file():
                    return record
        evidence = Path("evidence") / path
        if evidence.is_file():
            return evidence
    return path
