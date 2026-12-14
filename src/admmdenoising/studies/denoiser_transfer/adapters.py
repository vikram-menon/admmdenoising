"""Stateless color adapters. No split, reference or scoring arguments."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from admmdenoising.models.oidn import OIDN, OIDNFilter

from .plan import ART, BASE, CFG, OIDNS, check_run, immutable, require, sha256


class RGBFilter(OIDNFilter):
    """OIDN RT with only a color input. Keep both buffers alive until release."""

    def __init__(self, device, shape):
        """Bind only color and output buffers to isolate the effect of removing OIDN guides."""
        if len(shape) != 3 or shape[2] != 3:
            raise ValueError("Expected H x W x RGB")
        self.oidn = device
        self.color = np.empty(shape, np.float32)
        self.output = np.empty_like(self.color)
        self.handle = device.NewFilter(device.device, b"RT")
        try:
            device.check()
            for name, image in ((b"color", self.color), (b"output", self.output)):
                device.SetSharedFilterImage(
                    self.handle, name, image.ctypes.data, 3, shape[1], shape[0], 0, 0, 0
                )
            device.SetFilterBool(self.handle, b"hdr", True)
            device.SetFilterBool(self.handle, b"cleanAux", False)
            device.CommitFilter(self.handle)
            device.check()
        except Exception:
            if self.handle:
                device.ReleaseFilter(self.handle)
            raise


def network(path=None):
    """DPIR UNetRes. Channel widths and skip placement are fixed by the color checkpoint."""
    import torch
    from torch import nn

    class Block(nn.Module):
        """Residual convolution pair at a fixed channel width."""

        def __init__(self, n):
            """Match the residual layers expected by the DRUNet checkpoint."""
            super().__init__()
            self.res = nn.Sequential(
                nn.Conv2d(n, n, 3, padding=1, bias=False),
                nn.ReLU(),
                nn.Conv2d(n, n, 3, padding=1, bias=False),
            )

        def forward(self, x):
            """Add the learned correction to the input features."""
            return x + self.res(x)

    class ColorUNet(nn.Module):
        """Color DRUNet with additive skips between matching resolutions."""

        def __init__(self):
            """Build the encoder, bottleneck and decoder using checkpoint layer names."""
            super().__init__()
            self.m_head = nn.Conv2d(4, 64, 3, padding=1, bias=False)
            for i, n in enumerate((64, 128, 256), 1):
                setattr(
                    self,
                    f"m_down{i}",
                    nn.Sequential(
                        *(Block(n) for _ in range(4)), nn.Conv2d(n, 2 * n, 2, 2, bias=False)
                    ),
                )
                setattr(
                    self,
                    f"m_up{i}",
                    nn.Sequential(
                        nn.ConvTranspose2d(2 * n, n, 2, 2, bias=False),
                        *(Block(n) for _ in range(4)),
                    ),
                )
            self.m_body = nn.Sequential(*(Block(512) for _ in range(4)))
            self.m_tail = nn.Conv2d(64, 3, 3, padding=1, bias=False)

        def forward(self, x):
            """Restore detail by adding each encoder feature map at its decoder resolution."""
            a = self.m_head(x)
            b = self.m_down1(a)
            c = self.m_down2(b)
            d = self.m_down3(c)
            v = self.m_up3(self.m_body(d) + d)
            return self.m_tail(self.m_up1(self.m_up2(v + c) + b) + a)

    path = path or BASE / "drunet_color.pth"
    require(path, CFG["drunet_sha256"])
    model = ColorUNet()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model.eval()


def session(graph, index):
    """Create a DirectML inference session for the selected adapter."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    run = ort.InferenceSession(
        str(graph), options, [("DmlExecutionProvider", {"device_id": index})]
    )
    run.disable_fallback()
    assert run.get_providers()[0] == "DmlExecutionProvider"
    return run


def drunet(index):
    """Export the color network to ONNX and verify the registered weights."""
    import torch

    path = ART / "drunet.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".pending.onnx")
        torch.onnx.export(
            network(),
            (torch.zeros(1, 4, 256, 256),),
            tmp,
            dynamo=False,
            opset_version=17,
            input_names=["image"],
            output_names=["out"],
        )
        tmp.replace(path)
    immutable(
        ART / "drunet.json",
        dict(sha256=sha256(path), checkpoint=CFG["drunet_sha256"], source=sha256(Path(__file__))),
    )
    return session(path, index)


class Transformed:
    """Adapt bounded-domain color denoisers to the linear HDR solver."""

    def __init__(self, m, sigma, graph=None):
        """Fix the model, noise level and optional graph for a single observation."""
        self.model, self.sigma, self.graph = m, sigma, graph
        self.encoded = []

    def bounded(self, image):
        """Filter encoded RGB with BM3D or a padded four-channel DRUNet."""
        h, w = image.shape[:2]
        if self.model == "bm3d":
            from .bm3d import color

            return color(image, self.sigma)
        # Three downsampling stages require multiples of eight. Pad the trailing edges and crop
        # back to the original extent after inference.
        padded = np.pad(image, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)), mode="edge")
        u = np.empty((1, 4, *padded.shape[:2]), dtype="f")
        u[0, :3] = padded.transpose(2, 0, 1)
        u[0, 3] = self.sigma
        if callable(self.graph):
            output = self.graph(u)
        elif u.shape[2:] != (256, 256):
            # Synthetic odd-size unit checks only. Evaluation uses 256² DirectML.
            import torch

            with torch.inference_mode():
                output = network()(torch.from_numpy(u)).numpy()
        else:
            output = self.graph.run(["out"], {"image": u})[0]
        return output[0, :, :h, :w].transpose(1, 2, 0)

    def __call__(self, x):
        # Same HDRTransform used by E05, tensor operations on CPU.
        """Encode linear RGB, retain the filtered network output for diagnostics and decode."""
        import torch

        from admmdenoising.models.ffdnet import HDRTransform

        t = HDRTransform(0.12, 4.0)
        z = self.bounded(t.encode(torch.from_numpy(x)).numpy())
        self.encoded[:] = [z]
        return t.decode(torch.as_tensor(z, dtype=torch.float32)).contiguous().numpy()


@contextmanager
def backend(model):
    """Acquire native resources and release device handles after evaluation."""
    import torch

    start = perf_counter()
    plan = check_run()["backend"]
    torch.set_num_threads(CFG["threads"] if model in ("frozen", "1k-spatial", "1k-uniform") else 1)
    with ExitStack() as stack:
        models = {}
        dev = None
        if model in OIDNS:
            record = plan["assets"]["oidn"]
            for p, h in record["dlls"].items():
                from pathlib import Path

                require(Path(p), h)
            dev = stack.enter_context(OIDN(record["path"], CFG["threads"]))
            assert dev.version == record["version"] == 20303
        if model in ("1k-spatial", "1k-uniform", "frozen", "drunet"):
            from pathlib import Path

            import onnxruntime as ort

            from admmdenoising.studies.pooled_variance.device import dxgi_names

            assert dxgi_names() == plan["gpu"]["dxgi"]
            for name, h in plan["directml"]["runtime_sha256"].items():
                require(Path(ort.__file__).parent / "capi" / name, h)
            idx = plan["gpu"]["adapter"]
            if model == "drunet":
                models[model] = drunet(idx)
            else:
                from admmdenoising.models.ffdnet import ColorFFDNet
                from admmdenoising.studies.iteration_count.directml import DirectMLStack

                g = plan["directml"]["exports"][model]
                require(Path(g["path"]), g["sha256"])
                net = ColorFFDNet().eval()
                net.model = DirectMLStack(net.model, session(g["path"], idx))
                models[model] = net
        if model == "bm3d":
            import bm3d
        yield (models, dev), perf_counter() - start
    if dev is not None:
        assert dev.device is None


@contextmanager
def bind(resources, m, bundle, c):
    """Bind a model to immutable observation guides and a fixed conditioning field."""
    from admmdenoising.models.ffdnet import HDRTransform
    from admmdenoising.studies.sample_statistics.engine import adapters

    models, device = resources
    with ExitStack() as stack:
        if m == "oidn-rgb":
            denoise = stack.enter_context(RGBFilter(device, bundle["beauty"].shape))
            encoded = None
        elif m in ("drunet", "bm3d"):
            denoise = Transformed(m, c, models.get(m))
            encoded = denoise.encoded
        else:
            denoise, encoded = adapters(
                stack, m, models, device, bundle, c, HDRTransform(0.12, 4.0)
            )
            if m == "oidn":
                assert np.array_equal(denoise.normal, bundle["normal"])
                assert np.array_equal(denoise.albedo, bundle["albedo"])
            elif m == "1k-spatial":
                assert np.array_equal(denoise.sigma.numpy()[0, 0], c)
        yield denoise, encoded
    if m in OIDNS:
        assert denoise.handle is None
