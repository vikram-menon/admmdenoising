import mitsuba_oidn
import numpy as np
import numpy.typing as npt
import torch

from common import get_pp_info_mat, to_log, to_lin
from unet import InformationNetwork

import mitsuba_oidn
import numpy as np
import numpy.typing as npt
import torch

from common import get_pp_info_mat, to_log, to_lin
from unet import InformationNetwork


def denoise(img: npt.NDArray, device: str = "cpu") -> npt.NDArray:
    res = mitsuba_oidn.denoise(torch.from_numpy(img).clamp(min = 0).float().to(device))
    assert isinstance(res, torch.Tensor)
    return res.cpu().numpy()


@torch.no_grad()
def pnp_admm(y_linear: npt.NDArray, omega: npt.NDArray, device: str = "cpu", p: float  = 1, num_iters = 50):
    y_linear = y_linear.astype(np.float64)
    oy = omega @ y_linear[..., None]
    A = omega + p * np.eye(3, dtype = np.float64)
    x = y_linear.copy()
    v = x.copy()
    u = np.zeros_like(x)

    for i in range(num_iters):
        b = oy + p * (v - u)[..., None]
        x = np.linalg.solve(A, b)[..., 0]
        v = denoise(x + u, device)
        u += (x - v)

    return v