import unittest

import numpy as np

from admmdenoising.core.solver import solve


class SolverTests(unittest.TestCase):
    def test_constant_map_matches_scalar_and_independent_scalar_recurrence(self):
        """Check that constant map matches scalar and independent scalar recurrence."""
        rng = np.random.default_rng(12)
        y = rng.random((5, 7, 3), dtype=np.float32) * 4
        rho = 0.375

        def denoise(image):
            """Apply the configured denoiser for test solver."""
            return (image + np.roll(image, 1, axis=0)) * np.float32(0.45)

        scalar = solve(y, rho, denoise, 9)
        diagonal = solve(y, np.full(y.shape[:2], rho), denoise, 9)
        np.testing.assert_array_equal(scalar.image, diagonal.image)
        self.assertEqual(scalar.history, diagonal.history)
        z, u = y, np.zeros_like(y)
        for _ in range(9):
            x = (y + rho * (z - u)) / (1 + rho)
            z = denoise(x + u)
            u += x - z
        np.testing.assert_array_equal(scalar.image, z)

    def test_larger_penalty_moves_second_input_towards_denoised_iterate(self):
        """Check that larger penalty moves second input towards denoised iterate."""
        y = np.ones((1, 2, 3), dtype=np.float32)
        inputs = []
        result = solve(
            y,
            [[0.25, 4]],
            lambda image: image * 0.75,
            2,
            observe_input=lambda step, image: inputs.append(image),
        )
        np.testing.assert_array_equal(inputs[0], y)
        self.assertTrue(np.all(inputs[1][:, 1] < inputs[1][:, 0]))
        self.assertAlmostEqual(result.history[0].primal_rms, 0.25)
        self.assertAlmostEqual(
            result.history[0].dual_rms, float(np.sqrt((0.25**2 + 4**2) / 2) * 0.25)
        )

    def test_rejects_invalid_penalties_and_denoiser_output(self):
        """Check that rejects invalid penalties and denoiser output."""
        y = np.zeros((1, 2, 3), dtype=np.float32)
        for penalty in (0, -2, np.nan, np.inf, np.zeros(y.shape)):
            with self.subTest(penalty=penalty), self.assertRaises(ValueError):
                solve(y, penalty, lambda image: image, 1)
        with self.assertRaises(ValueError):
            solve(y, 1, lambda image: np.full_like(image, np.nan), 1)
