import math
from typing import cast

import mitsuba_oidn
import numpy as np
import numpy.typing as npt
import torch

from common import create_features
from unet import InformationNetwork


@torch.no_grad()
def admm_network(y_linear: npt.NDArray, network: InformationNetwork, spp: int, device: torch.device , p: float  = 1e-3, eta: float = 0.5, gamma: float = 1.5, num_iters = 50):
    print("Running ADMM")
    feat = torch.from_numpy(create_features(y_linear, spp)).unsqueeze(0).to(device)
    L = network(feat)[0].cpu().numpy()
    omega = L @ L.transpose(-1, -2)
    I = np.eye(3, dtype = np.float32)
    x = y_linear.copy()
    v = x.copy()
    u = np.zeros_like(x)

    delta = np.inf
    for i in range(num_iters):
        print(f"Progress: {i + 1}/{num_iters}", end = "\r", flush = True)
        A = omega + p * I
        b = omega @ y_linear[..., None] + p * (v - u)[..., None]
        x_hat = np.linalg.solve(A, b)[..., 0]

        v_hat = cast(npt.NDArray, mitsuba_oidn.denoise(torch.from_numpy(x_hat + u).to(device), device = device))
        if isinstance(v_hat, torch.Tensor):
            v_hat = v_hat.cpu().numpy()

        u_hat = u + (x_hat - v_hat)

        delta_hat = np.linalg.norm(x_hat - x)
        delta_hat += np.linalg.norm(u_hat - u)
        delta_hat += np.linalg.norm(v_hat - v)
        delta_hat /= math.sqrt(x.size)

        if(delta_hat >= (eta * delta)):
            p *= gamma
        delta = delta_hat

        x = x_hat
        v = v_hat
        u = u_hat  

    print("\n")
    return v