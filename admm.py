import mitsuba_oidn
import numpy as np
import numpy.typing as npt
import torch

from common import get_pp_info_mat, to_log
from unet import InformationNetwork


def oidn_denoise(img: npt.NDArray, device: str = "cpu") -> npt.NDArray:
    denoiser_input = to_log(img).to(device)
    res = mitsuba_oidn.denoise(denoiser_input, device=device)
    if isinstance(res, torch.Tensor):
        res = res.cpu().numpy()
    return res
    

@torch.no_grad()
def pnp_admm_network(y_linear: npt.NDArray, network: InformationNetwork, spp: int, device: str = "cpu", denoiser: str = "oidn", p: float  = 1, num_iters = 50):
    print("Running ADMM")
    omega = get_pp_info_mat(y_linear, network, device, spp)
    y_linear = y_linear.astype(np.float64)
    oy = omega @ y_linear[..., None]
    A = omega + p * np.eye(3, dtype = np.float64)
    x = y_linear.copy()
    v = x.copy()
    u = np.zeros_like(x)

    for i in range(num_iters):
        print(f"Progress: {i + 1}/{num_iters}", end = "\r", flush = True)
        b = oy + p * (v - u)[..., None]
        x = np.linalg.solve(A, b)[..., 0]

        denoiser_lin_input = to_log(x + u)
        if denoiser == "oidn":
            v = mitsuba_oidn.denoise(torch.from_numpy(denoiser_lin_input).to(device), device=device)
        else: 
            raise ValueError(f"Unsupported denoiser {denoiser}")

        u += (x - v)

    print("\n")
    return v