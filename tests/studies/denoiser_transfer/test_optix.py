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
    """Exercise staged OptiX plans without a GPU."""

    def test_identity_calls_and_input_isolation(self):
        """Check unit-penalty calls and exactly which inputs reach the adapter."""
        y = np.random.default_rng(74006).random((256, 256, 3), dtype=np.float32)
        w = np.ones(y.shape[:2], "f")
        jobs = [
            single("optix", None),
            *methods("optix", None, [2, 8], [1, 0.5], [("scalar", None)]),
        ]
        observed = []

        class TestFilter:
            """Record filter arguments and emulate deterministic denoising."""

            def __init__(self, obs, mode):
                """Capture the observation field names passed to the backend."""
                observed.append(set(obs))

            def __call__(self, x):
                """Save a copy of each input and return a predictable attenuation."""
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
            # The first entry records the adapter's field names. Two eight-call trajectories share
            # the first prediction, leaving fifteen input snapshots.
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
        """Reject locked worker execution when the required lock is missing."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.json"
            path.write_text(json.dumps(dict(stage="locked", lock="")))
            with self.assertRaises(AssertionError):
                worker.batch(path)


if __name__ == "__main__":
    unittest.main()
