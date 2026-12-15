"""Run every W variant on one scene at one SPP, so you can see what the learned W is doing.

Imports from your modules (adjust names if yours differ):
    admm.py   : denoise, pnp_admm
    common.py : get_pp_info_mat, psnr, rel_mse, oracle_blend, isotropic, diagonal, shuffled, shifted
"""
import numpy as np

from admm import denoise, pnp_admm
from common import (diagonal, get_pp_info_mat, isotropic, oracle_blend, psnr,
                    rel_mse, shifted, shuffled)


def _score(img, ref):
    return {
        "psnr": psnr(img, ref),
        "relmse": rel_mse(img, ref),
        "mean_ratio": float(img.mean() / max(ref.mean(), 1e-12)),   # <1 means energy loss
    }


def evaluate_variants(buckets, aux, ref, network, device, spp,
                      rho_identity, rho_learned, iters, return_images=False):
    """buckets: (K,H,W,3) linear, aux: (H,W,6), ref: (H,W,3) linear.
    rho_identity / rho_learned: tuned values for those methods (rho is relative to W,
    and your get_pp_info_mat is normalised so median W ~ 1, same scale as identity).
    The learned-W variants all reuse rho_learned so only W changes between them."""
    noisy = buckets.mean(axis = 0)                                          # (H,W,3)
    H, W = noisy.shape[:2]

    learned = get_pp_info_mat(buckets, aux, network, device, spp)           # (H,W,3,3)
    identity = np.broadcast_to(np.eye(3, dtype = np.float64), (H, W, 3, 3)).copy()
    assert learned.shape == identity.shape, (learned.shape, identity.shape)

    oidn = denoise(np.clip(noisy, 0, None), device)

    omegas = {
        "identity":         (identity,           rho_identity),
        "learned":          (learned,            rho_learned),
        "learned_isotropic": (isotropic(learned), rho_learned),   # per-pixel scale only
        "learned_diagonal":  (diagonal(learned),  rho_learned),   # drop cross-channel terms
        "learned_shifted":   (shifted(learned),   rho_learned),   # misaligned, still smooth
        "learned_shuffled":  (shuffled(learned),  rho_learned),   # same values, random places
    }

    images = {
        "noisy": noisy,
        "oidn": oidn,
        "oracle_blend": oracle_blend(noisy, oidn, ref),            # uses ref: upper bound only
    }
    for name, (omega, rho) in omegas.items():
        images[name] = pnp_admm(noisy, omega, device, p = rho, num_iters = iters)

    scores = {name: _score(img, ref) for name, img in images.items()}
    return (scores, images) if return_images else scores


def summarize(results, spps):
    """results[scene][spp][variant] = {psnr, relmse, mean_ratio}. Prints mean PSNR per
    variant and SPP, plus the difference to 'learned'."""
    variants = list(next(iter(next(iter(results.values())).values())).keys())
    print(f"{'variant':<20}" + "".join(f"{s:>10}" for s in spps) + "   (mean PSNR over scenes)")
    for v in variants:
        row = [np.mean([results[sc][s][v]["psnr"] for sc in results]) for s in spps]
        print(f"{v:<20}" + "".join(f"{x:>10.2f}" for x in row))
    print(f"\n{'vs learned':<20}" + "".join(f"{s:>10}" for s in spps))
    for v in variants:
        d = [np.mean([results[sc][s][v]["psnr"] - results[sc][s]["learned"]["psnr"]
                      for sc in results]) for s in spps]
        print(f"{v:<20}" + "".join(f"{x:>+10.2f}" for x in d))