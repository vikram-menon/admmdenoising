"""Run the three fixed-size E02 FFDNet convolution stacks through DirectML."""

import importlib
from pathlib import Path
from time import perf_counter

import torch

from admmdenoising.core.experiment_data import read_json, sha256, write_json


class DirectMLStack(torch.nn.Module):
    """Adapt a DirectML convolution graph to FFDNet's PyTorch module interface."""

    def __init__(self, source, session):
        """Keep the original stack and its exported inference session together."""
        super().__init__()
        self.source = source
        self.session = session

    def forward(self, packed):
        """Run packed RGB and noise channels through the graph and return a CPU tensor."""
        (prediction,) = self.session.run(["output"], {"input": packed.contiguous().numpy()})
        return torch.from_numpy(prediction)


def activate(models, assets, artifact, adapter):
    """Export the fixed-size stacks, activate the selected adapter and record setup time."""
    onnx = importlib.import_module("onnx")
    ort = importlib.import_module("onnxruntime")
    dependencies = Path(ort.__file__).parent / "capi"
    backend = {
        "adapter_index": adapter,
        "ort": ort.__version__,
        "onnx": onnx.__version__,
        "source_sha256": sha256(Path(__file__)),
        "runtime_sha256": {
            p.name: sha256(p)
            for p in sorted(dependencies.iterdir())
            if p.suffix in (".dll", ".pyd")
        },
    }
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("Install the pinned ONNX Runtime DirectML build for E02")
    exports, setup_seconds = {}, {}
    for key in ("frozen", "1k-uniform", "1k-spatial"):
        start = perf_counter()
        source = models[key].model
        graph = artifact / "models" / f"{key}.onnx"
        record = graph.with_suffix(".json")
        export_plan = {
            "checkpoint_sha256": assets[key]["sha256"],
            "state_key": assets[key].get("state_key"),
            "onnx_version": onnx.__version__,
            "torch_version": str(torch.__version__),
            "input_shape": [1, 13, 128, 128],
            "opset": 17,
            "precision": "float32",
        }
        if record.exists():
            saved = read_json(record)
            # Reuse a compiled graph only if its export settings and the bytes on disk both match.
            if saved["export"] != export_plan or saved["sha256"] != sha256(graph):
                raise ValueError(f"DirectML export provenance changed: {graph}")
        else:
            graph.parent.mkdir(parents=True, exist_ok=True)
            pending = graph.with_suffix(".pending.onnx")
            torch.onnx.export(
                source,
                (torch.zeros(export_plan["input_shape"]),),
                pending,
                dynamo=False,
                input_names=["input"],
                output_names=["output"],
                opset_version=17,
            )
            onnx.checker.check_model(str(pending))
            pending.replace(graph)
            saved = {"export": export_plan, "sha256": sha256(graph)}
            write_json(record, saved)
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            str(graph), options, [("DmlExecutionProvider", {"device_id": adapter})]
        )
        if session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError(f"DirectML provider initialization failed for {key}")
        models[key].model = DirectMLStack(source, session)
        exports[key] = {"path": str(graph), **saved}
        setup_seconds[key] = perf_counter() - start
    return {**backend, "exports": exports}, setup_seconds
