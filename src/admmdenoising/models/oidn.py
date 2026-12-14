"""A CPU adapter for the official Open Image Denoise 2.x C library."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np


class OIDN:
    """Own the native CPU device and the C functions used by its filters."""

    def __init__(self, library, threads):
        """Declare the C signatures and create a CPU device with the requested thread count."""
        library = Path(library).resolve(strict=True)
        search_path = os.add_dll_directory(str(library.parent)) if os.name == "nt" else None
        try:
            self.library = ct.CDLL(str(library))
            pointer, name, number, size = ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_size_t
            signatures = {
                "NewDevice": (pointer, number),
                "SetDeviceInt": (None, pointer, name, number),
                "CommitDevice": (None, pointer),
                "ReleaseDevice": (None, pointer),
                "GetDeviceError": (number, pointer, ct.POINTER(name)),
                "GetDeviceInt": (number, pointer, name),
                "NewFilter": (pointer, pointer, name),
                "SetSharedFilterImage": (
                    None,
                    pointer,
                    name,
                    pointer,
                    number,
                    size,
                    size,
                    size,
                    size,
                    size,
                ),
                "SetFilterBool": (None, pointer, name, ct.c_bool),
                "CommitFilter": (None, pointer),
                "ExecuteFilter": (None, pointer),
                "ReleaseFilter": (None, pointer),
            }
            for suffix, (returns, *arguments) in signatures.items():
                function = getattr(self.library, "oidn" + suffix)
                function.restype = returns
                function.argtypes = arguments
                setattr(self, suffix, function)
            self.device = None
            self.device = self.NewDevice(1)  # OIDN_DEVICE_TYPE_CPU
            if not self.device:
                self.check()
                raise RuntimeError("OIDN could not create a CPU device")
            self.SetDeviceInt(self.device, b"numThreads", threads)
            self.CommitDevice(self.device)
            self.check()
            self.version = self.GetDeviceInt(self.device, b"version")
            self.check()
        except Exception:
            if getattr(self, "device", None):
                self.ReleaseDevice(self.device)
            raise
        finally:
            if search_path is not None:
                search_path.close()

    def check(self):
        """Raise the native device error while the OIDN context is still alive."""
        message = ct.c_char_p()
        code = self.GetDeviceError(self.device, ct.byref(message))
        if code:
            reason = (message.value or b"Unknown error").decode(errors="replace")
            raise RuntimeError(f"OIDN error {code}: {reason}")

    def filter(self, albedo, normal):
        """Allocate a guided filter bound to this device and its auxiliary buffers."""
        return OIDNFilter(self, albedo, normal)

    def __enter__(self):
        """Return the device already initialized by the constructor."""
        return self

    def __exit__(self, *_):
        """Release the native device when leaving its context."""
        self.ReleaseDevice(self.device)
        self.device = None


class OIDNFilter:
    """Keep one committed ray-tracing filter and its shared buffers alive across ADMM steps."""

    def __init__(self, oidn, albedo, normal):
        """Bind contiguous guide, input and output arrays to one native HDR filter."""
        self.oidn = oidn
        self.albedo = np.ascontiguousarray(albedo, dtype=np.float32)
        self.normal = np.ascontiguousarray(normal, dtype=np.float32)
        self.color = np.empty(self.albedo.shape, dtype=np.float32)
        self.output = np.empty_like(self.color)
        if (
            self.color.ndim != 3
            or self.color.shape[-1] != 3
            or self.normal.shape != self.color.shape
        ):
            raise ValueError("Expected matched H x W x 3 OIDN guides")
        height, width = self.color.shape[:2]
        self.handle = oidn.NewFilter(oidn.device, b"RT")
        try:
            oidn.check()
            for slot, image in (
                (b"color", self.color),
                (b"output", self.output),
                (b"albedo", self.albedo),
                (b"normal", self.normal),
            ):
                # Keep every bound array alive for the lifetime of the CPU filter.
                oidn.SetSharedFilterImage(
                    self.handle, slot, image.ctypes.data, 3, width, height, 0, 0, 0
                )
            oidn.SetFilterBool(self.handle, b"hdr", True)
            oidn.SetFilterBool(self.handle, b"cleanAux", False)
            oidn.CommitFilter(self.handle)
            oidn.check()
        except Exception:
            if self.handle:
                oidn.ReleaseFilter(self.handle)
            raise

    def __call__(self, image):
        """Run the guided HDR filter on one linear RGB observation."""
        if image.shape != self.color.shape:
            raise ValueError("OIDN input shape must match its guides")
        # RT requires nonnegative radiance. The ADMM data step stays in linear HDR.
        np.maximum(image, 0, out=self.color)
        self.oidn.ExecuteFilter(self.handle)
        self.oidn.check()
        # The next invocation overwrites this native buffer. Preserve the previous iterate.
        return self.output.copy()

    def __enter__(self):
        """Expose the committed filter for repeated calls within this context."""
        return self

    def __exit__(self, *_):
        """Release the native filter before its owning device is closed."""
        self.oidn.ReleaseFilter(self.handle)
        self.handle = None
