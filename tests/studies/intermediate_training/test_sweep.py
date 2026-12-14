import unittest

import numpy as np

from admmdenoising.studies.intermediate_training.sweep_design import CENTERS, choose, folds, joint


class Selection(unittest.TestCase):
    def test_holdout_is_never_used(self):
        """Check that holdout is never used."""
        y = np.zeros((3, 3, 10))
        y[0] = 0.5
        y[1] = 0.6
        y[2] = 1
        for p, train in folds(list(range(10))):
            self.assertEqual(set(train), set(range(10)) - {p})
            poison = y.copy()
            poison[:, :, p] = np.nan
            self.assertEqual(choose(poison, poison, CENTERS, train, [0, 1, 2]), 0.125)
            poison[0, :, p] = 10
            poison[1:, :, p] = 0
            self.assertEqual(choose(poison, poison, CENTERS, train, [0, 1, 2]), 0.125)
            self.assertEqual(choose(poison, poison, CENTERS, list(range(10)), [0, 1, 2]), 0.75)

    def test_pair_selection_and_tie(self):
        """Check that pair selection and tie."""
        y = np.ones((3, 3, 10))
        c = y.copy()
        c[1] *= 0.9
        y[1] += 9e-8
        self.assertEqual(choose(y, c, CENTERS, [0, 2], [0, 1, 2]), 0.75)
        self.assertEqual(choose(y, np.ones_like(c), CENTERS, [0, 2], [0, 1, 2]), 0.125)
        y[2, 2] = 0.5
        self.assertEqual(choose(y, c, CENTERS, [0, 2], [0, 1, 2]), 0.5)
        self.assertEqual(choose(y, c, CENTERS, [0, 2], [0, 1]), 0.75)

    def test_joint(self):
        """Check that joint."""
        self.assertEqual(
            [joint(1, a, b) for a, b in [(2, 2), (2, 0.8), (0.8, 2), (0.8, 0.8), (1 + 1e-8, 2)]],
            ["both", "scalar_only", "once_only", "neither", "tie"],
        )
