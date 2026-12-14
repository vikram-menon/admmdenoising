"""Post-lock archive contract tests for the actual E10 reader and the E12 adapter."""

import os
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from admmdenoising.studies.intermediate_training.data import digest, read_json
from admmdenoising.studies.spatial_placement.design import checked_run, gate
from admmdenoising.studies.spatial_placement.transfer import Transfer, conditioning_hash


class ConditioningContract(unittest.TestCase):
    """Exercise the archive adapter independently of the original machine's source lock."""

    def setUp(self):
        """Reproduce the scalar receipt and CSV representation emitted by E10."""
        self.item = dict(c_sha256=None, sigma_255=15, alpha_C=0, conditioning="uniform")
        self.rows = {"mean": {"c_sha256": ""}}

    def test_scalar_receipt_and_broadcast(self):
        """Reconstruct the hash of a full-resolution constant conditioning field."""
        # The original receipt has no scalar array hash. The transfer adapter must reproduce the
        # digest of the field broadcast over all pixels.
        expected = digest(np.full((256, 256), 15 / 255, dtype=np.float32))
        self.assertEqual(conditioning_hash(self.item, self.rows, "uniform", "O"), expected)

    def test_missing_spatial_hash_refused(self):
        """Require a nonempty hash for every spatial field."""
        with self.assertRaisesRegex(ValueError, "Missing spatial C"):
            conditioning_hash(self.item, self.rows, "spatial", "O")

    def test_sigma_change_refused(self):
        """Reject a different noise level even if the conditioning type agrees."""
        self.item["sigma_255"] = 10
        with self.assertRaisesRegex(ValueError, "Uniform scalar provenance"):
            conditioning_hash(self.item, self.rows, "uniform", "O")

    def test_wrong_scalar_representation_refused(self):
        """Reject a spatial digest attached to a uniform receipt."""
        self.item["c_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Uniform scalar provenance"):
            conditioning_hash(self.item, self.rows, "uniform", "O")


@unittest.skipUnless(
    os.environ.get("E12_ORIGINAL_ARCHIVE") == "1",
    "Historical integration requires original source hashes and the full E10 prediction tree",
)
class ConditioningProvenance(unittest.TestCase):
    """Test conditioning checks against an actual locked training prediction."""

    @classmethod
    def setUpClass(cls):
        """Load one approved case and its paired direct predictions from the archive."""
        gate()
        source = Transfer(checked_run())
        e = source.cases[0]
        source.load(e)
        cls.entry = e
        cls.reader = source
        cls.case = e["case"]
        cls.seed = 62026
        cls.path = Path(source.ledger[cls.case, cls.seed, "uniform", "O"]["mean"]["prediction"])
        cls.doc = read_json(cls.path.parent / "receipt.json")
        with np.load(cls.path, allow_pickle=False) as z:
            cls.images = {
                name: z[name]
                for name in z.files
                if name.startswith("mixed-62026-") and name.endswith("/single")
            }

    def validate(self, g, doc):
        """Pass a candidate receipt through the production transfer reader."""
        key = self.case, self.seed, g, "O"
        return self.reader.source(
            self.entry,
            key,
            doc,
            self.images,
            self.reader.trained["receipts"][self.case],
            self.path,
            self.doc["sha256"],
        )[1]

    def test_scalar_receipt_and_broadcast(self):
        """Recover the full-frame constant noise digest from the original scalar receipt."""
        self.assertIsNone(self.doc["predictions"]["mixed-62026-uniform/single"]["c_sha256"])
        meta = self.validate("uniform", self.doc)
        self.assertEqual(meta["c_sha256"], digest(np.full((256, 256), 15 / 255, dtype=np.float32)))

    def test_missing_spatial_hash_refused(self):
        """Require a digest for a spatially varying field even when the image exists."""
        doc = deepcopy(self.doc)
        doc["predictions"]["mixed-62026-spatial/single"]["c_sha256"] = None
        with self.assertRaisesRegex(ValueError, "Missing spatial C"):
            self.validate("spatial", doc)

    def test_sigma_change_refused(self):
        """Reject a receipt whose noise scale differs from the registered setting."""
        doc = deepcopy(self.doc)
        doc["predictions"]["mixed-62026-uniform/single"]["sigma_255"] = 10
        with self.assertRaisesRegex(ValueError, "Uniform scalar provenance"):
            self.validate("uniform", doc)

    def test_wrong_scalar_representation_refused(self):
        """Refuse a spatial digest in the scalar-only archive field."""
        doc = deepcopy(self.doc)
        doc["predictions"]["mixed-62026-uniform/single"]["c_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Uniform scalar provenance"):
            self.validate("uniform", doc)
