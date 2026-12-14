"""Vectorized FFI for Tampere bm3d 3.0.9, two-stage color LC, scalar white noise only.

Keep the distributed color conversion, parameter selection, transforms and both
native kernels. Pass the same buffers through NumPy instead of a Python loop
over ctypes floats. Check against the unmodified public API before use.
"""

import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache(None)
def kernel(ht):
    """Load the native hard-thresholding or Wiener kernel for this stage."""
    from bm3d import bm3d_ctypes as api

    lib = ct.CDLL(api.get_dll_names()[int(not ht)])
    func = lib.bm3d_threshold_colored_interface if ht else lib.bm3d_wiener_colored_interface
    func.argtypes = api.ARGTYPES_THR if ht else api.ARGTYPES_WIE
    func.restype = ct.POINTER(ct.c_float)
    return func


def step(
    mode,
    z,
    psd,
    single_dim_psd,
    profile,
    t_fwd,
    t_inv,
    t_fwd_3d,
    t_inv_3d,
    wwin,
    channel_count,
    pre_block_matches,
    refiltering=False,
    y_hat=None,
):
    """Marshal the supported three-channel BM3D arguments and restore NumPy axis order."""
    from bm3d import bm3d_ctypes as api

    assert not refiltering and channel_count == 3 and pre_block_matches[0] == 0
    ht = mode == api.BM3DStages.HARD_THRESHOLDING

    def ptr(a, dtype=np.float32):
        """Keep contiguous buffers alive while the native code uses their addresses."""
        v = np.ascontiguousarray(a, dtype=dtype)
        return v.ctypes.data_as(ct.POINTER(np.ctypeslib.as_ctypes_type(dtype))) if v.size else None

    data = [ptr(z.T, np.float64)]
    if not ht:
        data.append(ptr(y_hat.T))
    bs = profile.get_block_size(mode)
    lam = np.atleast_1d(profile.lambda_thr3d)
    ans = kernel(ht)(
        *data,
        *([float(lam[0])] if ht else []),
        profile.get_step_size(mode),
        bs,
        profile.get_max_3d_size(mode),
        *z.shape[:2],
        profile.get_block_threshold(mode) * bs**2 / 255**2,
        (profile.get_search_window(mode) - 1) // 2,
        ptr(t_fwd.T),
        ptr(t_inv.T),
        ptr(api.flatten_transf(t_fwd_3d)),
        ptr(api.flatten_transf(t_inv_3d)),
        ptr([0] if len(lam) == 1 else [len(lam), *lam]) if ht else None,
        ptr(wwin.T, np.float64),
        ptr(api.format_psd(psd, single_dim_psd)),
        profile.nf,
        profile.k,
        *([profile.gamma] if ht else []),
        channel_count,
        ptr(pre_block_matches, np.int32),
    )
    return np.ctypeslib.as_array(ans, shape=z.shape[::-1]).T.astype(float), []


def color(image, sigma, *, stock=False):
    """Run both color BM3D stages and preserve channels with zero dynamic range."""
    import bm3d

    # Constant opponent components have zero range in the package scaler.
    # Preserve them exactly on the inverse, using a unit scale on those axes.
    p = bm3d.BM3DProfileLC()
    original = bm3d.bm3d_step
    if not stock:
        bm3d.bm3d_step = step
    try:
        with np.errstate(divide="raise", invalid="raise"):
            try:
                return bm3d.bm3d_rgb(image, sigma, profile=p)
            except FloatingPointError:
                if stock:
                    raise
                with np.errstate(divide="ignore", invalid="ignore"):
                    y, hi, lo, _, a = bm3d.rgb_to(image, "opp")
                const = hi == lo
                if not const.any():
                    raise
                if const.all():
                    return image.copy()
                y[..., const] = 0
                scale = np.sqrt((a * a).sum(1)) / np.where(const, 1.0, hi - lo)
                out = bm3d.bm3d(y, (sigma * scale)[None, None, :], profile=p)
                return bm3d.rgb_to(out, "opp", True, hi, lo)[0]
    finally:
        # Restore the package entry point even when a native call or color conversion fails.
        bm3d.bm3d_step = original
