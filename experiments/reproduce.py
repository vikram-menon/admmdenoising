"""Portable entry points for fresh measurements. Frozen paper evidence is read-only."""

import csv
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from admmdenoising.core import weights
from admmdenoising.core.weights import penalty_map
from admmdenoising.models.ffdnet import ColorFFDNet, FFDNetDenoiser, HDRTransform, load_pretrained
from admmdenoising.studies.bright_dark_errors.metrics import Reference
from admmdenoising.studies.pooled_variance.maps import Maps
from admmdenoising.studies.sample_statistics.engine import continuation, forward

from .inputs import target

HDR = HDRTransform(0.12, 4.0)


def recipes():
    """Read the fixed v2 layout order and camera poses used by the guided filter."""
    source = Path("results/records/pooled_variance/split-seeds.json")
    return {r["id"]: r for r in json.loads(source.read_text())["parents"]}


def observations(assets, split, limit=None):
    """List observations in the same layout, sample count and repeat order as E09."""
    root = assets / "data/renders"
    if split.endswith("-v2"):
        root = root / "v2"
    paths = sorted((root / split).glob("*/input-*.npz"))
    if not paths:
        raise FileNotFoundError(root / split)
    return paths[:limit]


def network(assets, name, seed, device):
    """Load one exported fit and keep all tensors on the requested inference device."""
    base = assets / "artifacts"
    if name == "frozen":
        return load_pretrained(base / "dependencies/ffdnet_color.pth", device)
    if name == "drunet":
        from admmdenoising.studies.denoiser_transfer.adapters import network as drunet

        return drunet(base / "training/followups/E06/drunet_color.pth").to(device)
    if name in ("oidn", "optix", "bm3d"):
        return None
    group, conditioning = name.rsplit("-", 1)
    if seed is None:
        path = base / "training/full-frame/colab-a100"
        if group == "2k":
            path = path / "extended"
        state = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
    else:
        path = base / "training/followups/E09/e09-20261212-paired/export"
        state = torch.load(path / f"{group}-{seed}-1000.pt", weights_only=True, map_location="cpu")[
            "state"
        ]
    net = ColorFFDNet()
    net.load_state_dict(state["model"][conditioning])
    return net.to(device).eval()


def adapter(stack, model, name, bundle, maps, folder, device):
    """Freeze low-sample conditioning and guides before varying solver weights."""
    if name == "oidn":
        from admmdenoising.models.oidn import OIDN

        library = os.environ.get("OIDN_LIBRARY")
        if not library:
            raise RuntimeError("Set OIDN_LIBRARY to the OpenImageDenoise shared library.")
        engine = stack.enter_context(OIDN(library, 8))
        return stack.enter_context(engine.filter(bundle["albedo"], bundle["normal"]))
    if name == "optix":
        from admmdenoising.studies.denoiser_transfer.optix import Optix

        return Optix(dict(bundle, camera=recipes()[folder.name]["camera"][:2]))
    if name in ("bm3d", "drunet"):
        from admmdenoising.studies.denoiser_transfer.adapters import Transformed

        def predict(image):
            """Feed the same four-channel tensor used by the DirectML graph to PyTorch."""
            with torch.inference_mode():
                return model(torch.from_numpy(image).to(device)).cpu().numpy()

        return Transformed(name, (10 if name == "bm3d" else 15) / 255, predict)
    mode = "spatial" if name.endswith("spatial") else "uniform"
    sigma = 10 if name == "frozen" and folder.parent.name.endswith("-v2") else 15
    return FFDNetDenoiser(model, HDR, maps.conditioning(mode, sigma)[0])


def penalty(policy, rho, maps, bundle, once):
    """Construct W from observation data only. Hold the conditioning map fixed."""
    if policy == "variance":
        v = (bundle["samples"] @ weights.LUMA).var(0, dtype=float, ddof=1) / len(bundle["samples"])
        return penalty_map(weights._scaled_score(v), rho, 0.9)
    if policy == "residual":
        from admmdenoising.studies.spatial_placement.maps import image_weights

        return image_weights(bundle["beauty"], once, True)["R"]
    if policy == "shifted":
        return np.roll(maps.weight("pooled", rho, 0.9), (64, 64), axis=(0, 1))
    names = {"dominance": "firefly", "shuffled": "fire-shuffled", "permuted": "pool-shuffled"}
    return maps.weight(names.get(policy, policy), rho, 0.9, 12026)


def predictions(key, study, name, bundle, maps, denoise):
    """Yield each requested prediction with its policy, mean penalty, step and time.

    The first result is the direct call. Its time and output also seed iterative comparisons.
    Each requested step is a snapshot of one continuous trajectory for that penalty, so its
    elapsed time includes the preceding steps. Preprocessing changes the input and therefore
    needs its own direct call.
    """
    y = bundle["beauty"]
    # At initialization z equals the observation and u is zero. Every penalty therefore starts with
    # the same denoiser input.
    once, first = forward(denoise, y, None)
    yield "single", None, 1, once, first["denoiser_seconds"]
    if key in ("E07", "E10") and name != "frozen":
        return
    rhos = study["rho"]
    for policy in study["policies"]:
        if policy == "single":
            continue
        if policy == "preprocess":
            from admmdenoising.studies.input_preprocessing.methods import grid, preprocess

            cfg = json.loads(Path("configs/protocols/input_preprocessing.json").read_text())
            samples = bundle["samples"]
            light = samples @ weights.LUMA
            for spec in grid(cfg, len(samples)):
                image = preprocess(cfg, spec, samples, y, light, maps.fire)
                z, meta = forward(denoise, image, None)
                yield spec[0], None, 1, z, meta["denoiser_seconds"]
            continue
        for rho in rhos[name] if isinstance(rhos, dict) else rhos:
            if key == "E11" and rho == 1 and policy != "dominance":
                continue
            w = penalty(policy, rho, maps, bundle, once)
            for k, z, trace in continuation(y, once, first, w, study["steps"], denoise):
                yield policy, rho, k, z, trace[-1]["solver_seconds"]


def settings(study, split, name):
    """Restrict held-out evaluation to the transferred roles and penalty centers."""
    options = study.get("overrides", {}).get(split, {})
    # Apply the model exception last so it can narrow a split-wide policy list.
    return {**study, **options.get("all", {}), **options.get(name, {})}


def region_report(bundle, images, path, out):
    """Decompose frozen-model errors by brightness, geometry and sample statistics."""
    from admmdenoising.studies.fog_and_smoke.metrics import diagnostics, score_frame

    cfg = json.loads(Path("configs/protocols/fog_and_smoke.json").read_text())["diagnostics"]
    fire, rse, _ = diagnostics(bundle["samples"], cfg)
    arms = {label: images[key] for label, key in zip("OSF", ("single", "scalar", "dominance"))}
    block = score_frame(bundle["beauty"], arms, {"mean": target(path.parent)}, fire, rse, cfg)
    name = "-".join([path.parent.parent.name, path.parent.name, path.stem])
    (out / (name + ".json")).write_text(json.dumps(block, allow_nan=False))


def score(args, study, key, seeds, out):
    """Record one score per observation and setting, retaining the scene for paired analysis."""
    writer = None
    with (out / "scores.csv").open("x", newline="") as stream:
        for name in [args.model] if args.model else study["models"]:
            # A frozen model has no training seed. Running it once per fitted seed would duplicate
            # its contribution to later comparisons.
            for seed in seeds if name.startswith(("mixed", "raw-only")) else [None]:
                model = network(args.assets, name, seed, args.device)
                for split in study["splits"]:
                    for path in observations(args.assets, split, args.limit):
                        with np.load(path) as data:
                            bundle = dict(data)
                        images = {}
                        maps = Maps(bundle)
                        # Keep the averaged high-sample target in the scorer. The adapter and
                        # weight builders see only observation data and direct predictions.
                        reference = Reference(bundle["beauty"], target(path.parent))
                        with ExitStack() as stack:
                            fn = adapter(stack, model, name, bundle, maps, path.parent, args.device)
                            for policy, rho, k, z, seconds in predictions(
                                key, settings(study, split, name), name, bundle, maps, fn
                            ):
                                if key == "E14":
                                    images[policy] = z
                                flags, errors = reference.score(z)
                                row = dict(
                                    split=split,
                                    layout=path.parent.name,
                                    input=path.stem,
                                    model=name,
                                    seed=seed,
                                    policy=policy,
                                    rho=rho,
                                    steps=k,
                                    solver_seconds=seconds,
                                    **errors,
                                    **flags,
                                )
                                if writer is None:
                                    writer = csv.DictWriter(stream, fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                        if key == "E14":
                            region_report(bundle, images, path, out)
                        stream.flush()


def execute(args, config, key, out):
    """Run fresh computation under a new output directory without touching source assets."""
    seeds = [args.seed] if args.seed else config["seeds"]
    study = config["experiments"][key]
    if args.action == "render":
        from admmdenoising.studies.pooled_variance.render import mi, render

        mi.set_variant("cuda_ad_rgb" if args.device == "cuda" else "llvm_ad_rgb")
        for rec in list(recipes().values())[: args.limit]:
            render(
                rec,
                dict(variant=mi.variant(), mitsuba=mi.__version__),
                out,
                args.assets / "data/renders/v2/assets",
            )
    elif args.action == "train":
        from .training import train

        train(args.assets, seeds, args.limit or 1000, args.device, out)
    else:
        (out / "study.json").write_text(json.dumps(study, indent=2))
        score(args, study, key, seeds, out)
