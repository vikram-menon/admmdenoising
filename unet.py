import torch
from torch import nn
from torch.functional import F
import numpy as np
import numpy.typing as npt


class ConvolutionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding = 1), 
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding = 1), 
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

    def forward(self, x: torch.Tensor):
        return self.layer(x)


def combine(x: torch.Tensor, skip: torch.Tensor):
    return torch.cat([x, skip], dim = 1)


def upscale(x: torch.Tensor):
    return F.interpolate(x, scale_factor = 2, mode = "bilinear", align_corners = False)


class InformationNetwork(nn.Module):
    def __init__(self, num_input_channels: int = 13, num_out_channels: int = 6, min_net_channels: int = 32):
        super().__init__()
        sizes = [min_net_channels, min_net_channels * 2, min_net_channels * 4, min_net_channels * 8, min_net_channels * 16]
        self.enc1 = ConvolutionBlock(num_input_channels, sizes[0])
        self.enc2 = ConvolutionBlock(sizes[0], sizes[1])
        self.enc3 = ConvolutionBlock(sizes[1], sizes[2])
        self.enc4 = ConvolutionBlock(sizes[2], sizes[3])
        self.bottom = ConvolutionBlock(sizes[3], sizes[4])
        self.dec4 = ConvolutionBlock(sizes[4] + sizes[3], sizes[3])
        self.dec3 = ConvolutionBlock(sizes[3] + sizes[2], sizes[2])
        self.dec2 = ConvolutionBlock(sizes[2] + sizes[1], sizes[1])
        self.dec1 = ConvolutionBlock(sizes[1] + sizes[0], sizes[0])
        self.out = nn.Conv2d(sizes[0], num_out_channels, 1)

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_out1 = self.enc1(x)
        enc_out2 = self.enc2(F.max_pool2d(enc_out1, 2))
        enc_out3 = self.enc3(F.max_pool2d(enc_out2, 2))
        enc_out4 = self.enc4(F.max_pool2d(enc_out3, 2))
        bottom_out = self.bottom(F.max_pool2d(enc_out4, 2))
        dec_out4 = self.dec4(combine(upscale(bottom_out), enc_out4))
        dec_out3 = self.dec3(combine(upscale(dec_out4), enc_out3))
        dec_out2 = self.dec2(combine(upscale(dec_out3), enc_out2))
        dec_out1 = self.dec1(combine(upscale(dec_out2), enc_out1))
        params = self.out(dec_out1)

        output = torch.zeros((x.shape[0], x.shape[-2], x.shape[-1], 3, 3), dtype = params.dtype, device = params.device)
        output[..., 0, 0] = params[:, 0].clamp(-8, 8).exp()
        output[..., 1, 0] = params[:, 1]
        output[..., 1, 1] = params[:, 2].clamp(-8, 8).exp()
        output[..., 2, 0] = params[:, 3]
        output[..., 2, 1] = params[:, 4]
        output[..., 2, 2] = params[:, 5].clamp(-8, 8).exp()

        return output


        




  


