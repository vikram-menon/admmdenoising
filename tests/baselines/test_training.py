"""Exercise full-frame training with known pixel and noise values."""

import unittest

import numpy as np
import torch

from admmdenoising.baselines.training import Corpus, loss_region


class TrainingBatchTests(unittest.TestCase):
    """Check alignment between training frames, targets and noise fields."""

    def test_full_frame_keeps_images_conditioning_and_boundary_loss(self):
        """Keep border pixels in both the network input and the full-frame loss."""
        # Bypass file loading so a single synthetic frame fully determines the expected batch.
        corpus = Corpus.__new__(Corpus)
        frame = np.arange(8 * 10 * 3, dtype=np.float32).reshape(8, 10, 3)
        noise_map = frame[:, :, 0]
        corpus.observations = [{"layout": "example"}]
        corpus.inputs = [frame[None]]
        corpus.sigmas = [noise_map]
        corpus.targets = {"example": frame + 1}
        config = {"seed": 0, "batch_size": 1, "patch_size": None, "loss_border": 0}

        image, target, noise = corpus.batch(config, 0, "cpu")
        torch.testing.assert_close(image[0], torch.from_numpy(frame).permute(2, 0, 1))
        torch.testing.assert_close(noise[0, 0], torch.from_numpy(noise_map))
        self.assertEqual(target[loss_region(config)].shape, (1, 3, 8, 10))
        self.assertEqual(target[loss_region(config)][0, 0, 0, 0].item(), 1)
        with self.assertRaises(ValueError):
            loss_region({**config, "loss_border": 1})
