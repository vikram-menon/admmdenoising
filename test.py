"""Run every W variant on a folder of scenes and print a summary table.

    python run_variants.py --scenes /path/to/test_scenes --checkpoint best_ckpt.pt \
        --rho-file best_rho.json --iters 50 --out variants.json

Try one scene first:  add  --max-scenes 1  (each scene/SPP does 6 ADMM runs).
Use the SAME --iters as the sweep that produced best_rho.json.
"""
import argparse
import json
from pathlib import Path

import torch

from common import SceneFileNameConfig, parse_scene
from eval_variants import evaluate_variants, summarize
from unet import InformationNetwork          # must build with the same input channels as training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type = Path, required = True)
    ap.add_argument("--checkpoint", type = Path, required = True)
    ap.add_argument("--out", type = Path, default = Path("variants.json"))
    ap.add_argument("--rho-file", type = Path, default = None, help = "best_rho.json from the sweep")
    ap.add_argument("--rho-identity", type = float, default = 1.0)
    ap.add_argument("--rho-learned", type = float, default = 1.0)
    ap.add_argument("--iters", type = int, default = 50)
    ap.add_argument("--spps", type = int, nargs = "+", default = [8, 16, 64, 256])
    ap.add_argument("--reference-spp", type = int, default = 4096)
    ap.add_argument("--max-scenes", type = int, default = None)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = InformationNetwork().to(device)
    network.load_state_dict(torch.load(a.checkpoint, map_location = device))
    network.eval()

    best_rho = json.loads(a.rho_file.read_text()) if a.rho_file else None
    scene_dirs = sorted(p for p in a.scenes.iterdir() if p.is_dir())[:a.max_scenes]

    results = {}
    for path in scene_dirs:
        scene = parse_scene(path, a.reference_spp, tuple(a.spps), SceneFileNameConfig())
        aux = scene.aux
        _, ref = scene.reference
        results[scene.name] = {}
        for spp in a.spps:
            rho_id = best_rho["identity"][str(spp)] if best_rho else a.rho_identity
            rho_ln = best_rho["learned"][str(spp)] if best_rho else a.rho_learned
            results[scene.name][spp] = evaluate_variants(
                scene.buckets[spp], aux, ref, network, device, spp,
                rho_identity = rho_id, rho_learned = rho_ln, iters = a.iters)
            print(f"{scene.name} {spp} spp done", flush = True)

    a.out.write_text(json.dumps(results, indent = 2))
    summarize(results, a.spps)
    print("saved", a.out)


if __name__ == "__main__":
    main()