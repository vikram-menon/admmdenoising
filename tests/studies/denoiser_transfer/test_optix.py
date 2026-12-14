"""OptiX transport and scalar controls, independent of native GPU availability."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from admmdenoising.studies.denoiser_transfer import optix as worker
from admmdenoising.studies.denoiser_transfer.plan import methods, single
from admmdenoising.studies.sample_statistics.engine import digest


class OptixControls(unittest.TestCase):
    def test_identity_calls_and_input_isolation(self):
        """Check that identity calls and input isolation."""
        y = np.random.default_rng(74006).random((256, 256, 3), dtype=np.float32)
        w = np.ones(y.shape[:2], "f")
        jobs = [
            single("optix", None),
            *methods("optix", None, [2, 8], [1, 0.5], [("scalar", None)]),
        ]
        observed = []

        class TestFilter:
            def __init__(self, obs, mode):
                """Initialize TestFilter with obs, mode."""
                observed.append(set(obs))

            def __call__(self, x):
                """Apply TestFilter with its bound parameters."""
                observed.append(x.copy())
                return x * np.float32(0.68)

        with tempfile.TemporaryDirectory() as temp, patch.object(worker, "Optix", TestFilter):
            src = Path(temp) / "input.npz"
            np.savez(
                src, beauty=y, camera=np.zeros((2, 3)), normal=y, albedo=y, fire=w, pooled=w, flat=w
            )
            spec = dict(
                input=str(src),
                sha256=worker.sha(src),
                y=digest(y),
                stage="matched",
                split="dev-v2",
                grid_sha256=None,
                time={},
                methods=jobs,
                weights={
                    m["trajectory_id"]: digest(w * m["rho"]) if m["rho"] else None for m in jobs
                },
            )
            worker.run_case(Path(temp), spec, "guided")
            self.assertEqual(observed[0], {"beauty", "camera", "normal", "albedo"})
            self.assertEqual(len(observed), 16)
            for inp in observed[1:9]:
                np.testing.assert_array_equal(inp, y)
            self.assertFalse(np.array_equal(observed[9], y))
            rows = json.loads((Path(temp) / "record.json").read_text())["results"]
            self.assertEqual([r["step"] for r in rows], [1, 2, 8, 2, 8])
            self.assertEqual(len({r["prediction_sha256"] for r in rows[:3]}), 1)
            self.assertFalse(any(r["scores"] for r in rows))
            for key, change in [("sha256", "bad"), ("grid_sha256", "bad")]:
                with self.assertRaises(AssertionError):
                    worker.run_case(Path(temp), dict(spec, **{key: change}), "guided")

    def test_locked_worker_needs_lock(self):
        """Check that locked worker needs lock."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.json"
            path.write_text(json.dumps(dict(stage="locked", lock="")))
            with self.assertRaises(AssertionError):
                worker.batch(path)


if __name__ == "__main__":
    unittest.main()
