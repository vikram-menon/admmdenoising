"""Check that the nested packages preserve experiment source and test lookup."""

import unittest
from pathlib import Path

from admmdenoising import paths


class FileLookupTests(unittest.TestCase):
    """Resolve archived names after reorganizing the source and test packages."""

    def test_source_and_test_records(self):
        """Find both common and study-specific dependencies from their recorded filenames."""
        self.assertEqual(paths.source_file("solver.py"), Path("src/admmdenoising/core/solver.py"))
        self.assertEqual(
            paths.source_file("e05_maps.py"),
            Path("src/admmdenoising/studies/pooled_variance/maps.py"),
        )
        self.assertEqual(
            paths.test_file("test_e09s.py"),
            Path("tests/studies/intermediate_training/test_sweep.py"),
        )

    def test_recorded_inputs(self):
        """A historical checksum must still identify the same held-out protocol input."""
        study = Path("results/records/pooled_variance")
        run = paths.archive_run_id(study)
        # Construct the old path exactly as it appears in the archived record, before lookup
        # translates it to the submission layout.
        old = Path("report/followups/E05") / run / "split-seeds.json"
        self.assertEqual(paths.recorded_file(old), study / old.name)
        self.assertTrue(paths.recorded_file(old).is_file())

    def test_ambiguous_or_missing_names(self):
        """Reject a missing file or a name shared by several packages."""
        with self.assertRaises(FileNotFoundError):
            paths.source_file("missing_module.py")
        with self.assertRaises(ValueError):
            paths.source_file("__init__.py")
