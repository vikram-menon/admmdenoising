"""Bind the renderer-independent E05 inference environment to a named DXGI adapter."""

import ctypes as ct
import json
import subprocess
import uuid
from pathlib import Path

from admmdenoising.core.experiment_data import read_json, sha256
from admmdenoising.studies.input_preprocessing.run import verify_history
from admmdenoising.studies.iteration_count.directml import activate
from admmdenoising.studies.pilot_checkpoints.run import load_assets, require_hash


def dxgi_names():
    # IDXGIFactory1::EnumAdapters1, IDXGIAdapter1::GetDesc1, IUnknown::Release.
    """Enumerate DXGI adapter names in the order used by DirectML."""
    factory = ct.c_void_p()
    guid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    if ct.windll.dxgi.CreateDXGIFactory1(ct.c_char_p(guid), ct.byref(factory)):
        raise OSError("CreateDXGIFactory1 failed")

    def call(obj, index, *argtypes):
        """Bind a COM virtual-table slot with the required argument types."""
        vt = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        return ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *argtypes)(vt[index])

    names = []
    try:
        # Keep the enumeration order because DirectML identifies an adapter by index even when the
        # experiment records it by name.
        for i in range(32):
            adapter = ct.c_void_p()
            hr = call(factory, 12, ct.c_uint, ct.c_void_p)(factory, i, ct.byref(adapter))
            if hr == -2005270526:  # DXGI_ERROR_NOT_FOUND
                break
            if hr:
                raise OSError(hr)
            try:
                desc = ct.create_unicode_buffer(256)
                if call(adapter, 10, ct.c_void_p)(adapter, desc):
                    raise OSError("GetDesc1 failed")
                names.append(desc.value)
            finally:
                call(adapter, 2)(adapter)
    finally:
        call(factory, 2)(factory)
    return names


def device(name):
    """Resolve the requested adapter name to its index and driver metadata."""
    names = dxgi_names()
    assert names.count(name) == 1, names
    result = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json",
        ]
    )
    (driver,) = [r["DriverVersion"] for r in json.loads(result) if r["Name"] == name]
    return {"dxgi": names, "adapter": names.index(name), "driver": driver, "name": name}


def backend(cfg):
    """Check the selected GPU, runtime and graph files before initializing inference."""
    import torch

    gpu = device(cfg["adapter"])
    e4 = read_json(Path("configs/protocols/input_preprocessing.json"))
    e2, _, _, _ = verify_history(e4)
    e1 = read_json(Path(e4["base_config"]))
    report = Path("report/followups/E04/e04-20261211-directml")
    require_hash(
        report / "selection.json",
        "3ad638528f90cbb61c0dd6c8c19b9e1194dbf1291fa4ae79f0476e4dbad7c106",
    )
    require_hash(
        report / "lock.json", "dd3edc679f9058fbf71fad39f82a396ea5f6aa080d35e9638d2e59352fab9ad8"
    )
    require_hash(
        report / "run.json", "63946e0489f2a6e14bc9e1661642dd9b34eedaaa8d7cf9d89378fd38576c15ba"
    )
    c2 = read_json(Path("configs/protocols/iteration_count.json"))
    require_hash(Path(c2["e01_report"]) / "run.json", c2["e01_manifest_sha256"])
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    settings, models, assets = load_assets(e1)
    assert assets == e2["assets"] and settings == e2["settings"]
    for saved in e2["directml"]["exports"].values():
        graph = Path(saved["path"])
        require_hash(graph, saved["sha256"])
        assert graph.with_suffix(".json").is_file()
    ort, setup = activate(
        models, assets, Path("artifacts/training/followups/E02") / e2["run_id"], gpu["adapter"]
    )
    assert ort == e2["directml"]
    for k in ort["exports"]:
        session = models[k].model.session
        session.disable_fallback()
        assert session.get_providers()[0] == "DmlExecutionProvider"
        assert (
            session.get_session_options().get_session_config_entry(
                "session.disable_cpu_ep_fallback"
            )
            == "1"
        )
    return (
        models,
        Path(e1["oidn"]),
        dict(
            gpu=gpu,
            provider="DmlExecutionProvider",
            fallback=False,
            directml=ort,
            assets=assets,
            settings=settings,
            threads=cfg["threads"],
            linked={
                p.as_posix(): sha256(p)
                for p in (
                    report / "selection.json",
                    report / "run.json",
                    report / "lock.json",
                    Path(c2["e01_report"]) / "run.json",
                    Path(e4["e03_report"]) / "lock.json",
                    Path("results/records/iteration_count/selected-by-k.json"),
                )
            },
        ),
        setup,
    )


if __name__ == "__main__":
    print(backend(read_json(Path("configs/protocols/pooled_variance.json")))[2]["gpu"])
