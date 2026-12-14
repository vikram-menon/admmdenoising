import unittest

import torch
from torch.nn import functional as F

from admmdenoising.models.ffdnet import ColorFFDNet, HDRTransform


class FFDNetTests(unittest.TestCase):
    def test_uniform_map_matches_scalar_and_original_packing(self):
        """Check that uniform map matches scalar and original packing."""
        torch.set_num_threads(1)
        model = ColorFFDNet().eval()
        image = torch.rand(1, 3, 9, 11, generator=torch.Generator().manual_seed(1))
        scale = torch.full((1, 1, 1, 1), 15 / 255)
        with torch.inference_mode():
            padded = F.pad(image, (0, 1, 0, 1), mode="replicate")
            packed = padded.reshape(1, 3, 5, 2, 6, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 12, 5, 6)
            expected = F.pixel_shuffle(
                model.model(torch.cat((packed, scale.repeat(1, 1, 5, 6)), 1)), 2
            )
            scalar = model(image, scale)
            torch.testing.assert_close(scalar, expected[:, :, :9, :11], rtol=0, atol=0)
            torch.testing.assert_close(
                scalar, model(image, scale.expand(1, 1, 9, 11)), rtol=0, atol=0
            )

    def test_hdr_round_trip_inside_range(self):
        """Check that hdr round trip inside range."""
        transform = HDRTransform(0.03, 4)
        image = torch.linspace(0, 4, 31)
        torch.testing.assert_close(transform.decode(transform.encode(image)), image)
