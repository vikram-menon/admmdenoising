"""
Resumable Monte Carlo render pipeline for learned-W PnP-ADMM denoising.

For each scene it writes (into OUT/<scene_name>/):
  meta.json              scene parameters (procedural scenes)
  aux.npy                (H,W,6) float32  albedo(3) + shading normal(3)
  buckets_spp{S}.npy     (K,H,W,3) float32  K independent renders of S/K spp each
                         (mean over axis 0 = the noisy image at S spp)
  ref.npy                (H,W,3) float32  high-spp reference
  ref.png                tone-mapped preview for sanity checking

Every file is written atomically and skipped if it already exists, so a
killed Colab/Slurm job can simply be restarted with the same command.

Examples
  # smoke test (about a minute)
  python render_scenes.py --out ./renders_test --n-scenes 1 --res 128 \
      --spps 4 16 --ref-spp 64

  # training set: 100 procedural scenes
  python render_scenes.py --out /content/drive/MyDrive/cmsc740/renders \
      --n-scenes 100 --res 256 --spps 4 16 64 256 --ref-spp 2048

  # held-out real test scenes (Bitterli XML files)
  python render_scenes.py --out /content/drive/MyDrive/cmsc740/test \
      --n-scenes 0 --xml scenes/cornell-box/scene.xml scenes/veach-ajar/scene.xml \
      --res 256 --spps 16 64 256 --ref-spp 4096
"""
import argparse
import json
import os
import shutil
import time
import zlib

import numpy as np
import mitsuba as mi


# --------------------------------------------------------------------------
# Variant selection
# --------------------------------------------------------------------------
def pick_variant(name=None):
    if name:
        mi.set_variant(name)
        return name
    has_gpu = shutil.which("nvidia-smi") is not None
    order = (["cuda_ad_rgb"] if has_gpu else []) + ["llvm_ad_rgb", "scalar_rgb"]
    avail = mi.variants()
    for v in order:
        if v in avail:
            try:
                mi.set_variant(v)
                return v
            except Exception:
                continue
    raise RuntimeError("No usable Mitsuba variant found")


# --------------------------------------------------------------------------
# Procedural scene generator
# --------------------------------------------------------------------------
def _color(rng, lo=0.1, hi=0.9):
    return [float(c) for c in rng.uniform(lo, hi, 3)]


def _bsdf(rng, kind):
    if kind == "diffuse":
        return {"type": "diffuse",
                "reflectance": {"type": "rgb", "value": _color(rng)}}
    if kind == "roughconductor":
        return {"type": "roughconductor", "distribution": "ggx",
                "alpha": float(rng.uniform(0.03, 0.5)),
                "material": str(rng.choice(["Cu", "Au", "Al", "Ag"]))}
    if kind == "roughplastic":
        return {"type": "roughplastic", "distribution": "ggx",
                "alpha": float(rng.uniform(0.03, 0.4)),
                "diffuse_reflectance": {"type": "rgb", "value": _color(rng)}}
    if kind == "dielectric":
        return {"type": "dielectric", "int_ior": float(rng.uniform(1.3, 1.8))}
    raise ValueError(kind)


def make_procedural_scene(sid, res):
    """Closed-ish room (open toward the camera) with random objects and lights.
    Small bright lights + glass/glossy objects produce fireflies and caustics."""
    rng = np.random.default_rng(sid)
    T = mi.ScalarTransform4f
    meta = {"scene_id": int(sid), "objects": [], "lights": []}

    d = {"type": "scene",
         "integrator": {"type": "path", "max_depth": int(rng.integers(5, 9))}}

    # Room: x,z in [-3,3], y in [0,4]. Rectangles face +z by default.
    wall = lambda: {"type": "diffuse",
                    "reflectance": {"type": "rgb", "value": _color(rng, 0.3, 0.85)}}
    d["floor"] = {"type": "rectangle", "bsdf": wall(),
                  "to_world": T().rotate([1, 0, 0], -90).scale([3, 3, 1])}
    d["back"] = {"type": "rectangle", "bsdf": wall(),
                 "to_world": T().translate([0, 2, -3]).scale([3, 2, 1])}
    d["left"] = {"type": "rectangle", "bsdf": wall(),
                 "to_world": T().translate([-3, 2, 0]).rotate([0, 1, 0], 90).scale([3, 2, 1])}
    d["right"] = {"type": "rectangle", "bsdf": wall(),
                  "to_world": T().translate([3, 2, 0]).rotate([0, 1, 0], -90).scale([3, 2, 1])}
    d["ceiling"] = {"type": "rectangle", "bsdf": wall(),
                    "to_world": T().translate([0, 4, 0]).rotate([1, 0, 0], 90).scale([3, 3, 1])}

    # Objects (sitting on the floor). First one is forced glass/glossy.
    n_obj = int(rng.integers(2, 6))
    for i in range(n_obj):
        if i == 0:
            kind = str(rng.choice(["dielectric", "roughconductor"]))
        else:
            kind = str(rng.choice(["diffuse", "roughconductor", "roughplastic", "dielectric"],
                                  p=[0.35, 0.25, 0.2, 0.2]))
        r = float(rng.uniform(0.3, 0.9))
        x, z = (float(v) for v in rng.uniform(-2.0, 2.0, 2))
        shape = str(rng.choice(["sphere", "cube"]))
        tf = T().translate([x, r, z])
        if shape == "cube":
            tf = tf.rotate([0, 1, 0], float(rng.uniform(0, 90)))
        tf = tf.scale([r, r, r])
        d[f"obj{i}"] = {"type": shape, "to_world": tf, "bsdf": _bsdf(rng, kind)}
        meta["objects"].append({"shape": shape, "bsdf": kind, "r": r, "x": x, "z": z})

    # Lights: small and bright on purpose (noisy).
    n_lights = int(rng.integers(1, 3))
    for i in range(n_lights):
        rad = float(np.exp(rng.uniform(np.log(8), np.log(120))))
        lx, lz = (float(v) for v in rng.uniform(-1.8, 1.8, 2))
        if rng.random() < 0.5:
            s = float(rng.uniform(0.15, 0.6))
            d[f"light{i}"] = {
                "type": "rectangle",
                "to_world": T().translate([lx, 3.95, lz]).rotate([1, 0, 0], 90).scale([s, s, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [rad] * 3}}}
            meta["lights"].append({"kind": "rect", "size": s, "radiance": rad})
        else:
            r = float(rng.uniform(0.05, 0.2))
            ly = float(rng.uniform(2.0, 3.6))
            d[f"light{i}"] = {
                "type": "sphere",
                "to_world": T().translate([lx, ly, lz]).scale([r, r, r]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [rad * 2] * 3}}}
            meta["lights"].append({"kind": "sphere", "radius": r, "radiance": rad * 2})

    # Camera: outside the open front of the room.
    origin = [float(rng.uniform(-1.5, 1.5)), float(rng.uniform(1.2, 2.5)), float(rng.uniform(7.0, 9.0))]
    target = [float(rng.uniform(-0.5, 0.5)), float(rng.uniform(0.8, 1.5)), 0.0]
    d["sensor"] = {
        "type": "perspective", "fov": float(rng.uniform(35, 50)),
        "to_world": T().look_at(origin=origin, target=target, up=[0, 1, 0]),
        "sampler": {"type": "independent", "sample_count": 16},
        # box filter keeps neighbouring pixels' noise ~independent (diagonal-W assumption)
        "film": {"type": "hdrfilm", "width": res, "height": res,
                 "rfilter": {"type": "box"}, "pixel_format": "rgb"},
    }
    meta["camera"] = {"origin": origin, "target": target}
    return d, meta


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def render_mean(scene, spp, seed0, chunk, integrator=None):
    """Mean image at `spp` samples, rendered in chunks to bound GPU memory.
    Chunk i uses seed0+i. Returns (float32 HxWxC, actual_spp)."""
    n = max(1, -(-spp // chunk))        # ceil
    per = -(-spp // n)                  # ceil
    acc = None
    for i in range(n):
        kw = dict(spp=per, seed=int(seed0 + i))
        if integrator is not None:
            kw["integrator"] = integrator
        img = np.array(mi.render(scene, **kw), dtype=np.float64)
        acc = img if acc is None else acc + img
    out = np.nan_to_num(acc / n, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32), n * per


def save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_png(path, img):
    try:
        from PIL import Image
        x = np.clip(img[..., :3], 0, 1) ** (1 / 2.2)
        Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(path)
    except Exception as e:
        print(f"  (preview skipped: {e})")


def mirror_scene(out_root, mirror_root, name):
    """Copy a finished scene folder to mirror_root (e.g. a Drive folder).
    Only files missing from the mirror are copied; each copy is atomic."""
    if not mirror_root:
        return
    src = os.path.join(out_root, name)
    dst = os.path.join(mirror_root, name)
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        if fn.endswith(".tmp.npy") or os.path.exists(os.path.join(dst, fn)):
            continue
        tmp = os.path.join(dst, fn + ".part")
        shutil.copy2(os.path.join(src, fn), tmp)
        os.replace(tmp, os.path.join(dst, fn))
    print(f"  mirrored -> {dst}")


def render_scene(name, build_scene, out_root, spps, K, ref_spp, chunk, sid, do_aov):
    odir = os.path.join(out_root, name)
    os.makedirs(odir, exist_ok=True)
    f_aux = os.path.join(odir, "aux.npy")
    f_ref = os.path.join(odir, "ref.npy")
    f_bk = {s: os.path.join(odir, f"buckets_spp{s}.npy") for s in spps}

    todo = [p for p in f_bk.values() if not os.path.exists(p)]
    if not os.path.exists(f_ref):
        todo.append(f_ref)
    if do_aov and not os.path.exists(f_aux):
        todo.append(f_aux)
    if not todo:
        print(f"[skip] {name} (complete)")
        return

    t0 = time.time()
    scene, meta = build_scene()
    with open(os.path.join(odir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # Seed layout: scene*10000 + level*100 + bucket; reference at +9000.
    base = (sid % 100000) * 10000

    if do_aov and not os.path.exists(f_aux):
        aov = mi.load_dict({"type": "aov", "aovs": "albedo:albedo,nn:sh_normal",
                            "img": {"type": "path", "max_depth": 1}})
        arr, _ = render_mean(scene, 16, base + 8000, chunk, integrator=aov)
        save_npy(f_aux, arr[..., -6:])     # last 6 channels = albedo(3) + normal(3)
        print(f"  aux {arr.shape} -> saved (using last 6 channels)")

    for li, s in enumerate(spps):
        if os.path.exists(f_bk[s]):
            continue
        per = max(1, s // K)
        B = np.stack([render_mean(scene, per, base + li * 100 + k, chunk)[0] for k in range(K)])
        save_npy(f_bk[s], B)
        print(f"  {s:>5} spp ({K}x{per}) done  [{time.time() - t0:.0f}s]")

    if not os.path.exists(f_ref):
        ref, actual = render_mean(scene, ref_spp, base + 9000, chunk)
        save_npy(f_ref, ref)
        save_png(os.path.join(odir, "ref.png"), ref)
        print(f"  ref {actual} spp done  [{time.time() - t0:.0f}s]")
    print(f"[done] {name}  {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-scenes", type=int, default=10, help="procedural scenes")
    ap.add_argument("--start", type=int, default=0, help="first procedural scene id")
    ap.add_argument("--xml", nargs="*", default=[], help="Mitsuba XML scenes (e.g. Bitterli)")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spps", type=int, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--ref-spp", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128, help="max spp per mi.render call")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--no-aov", action="store_true")
    ap.add_argument("--mirror", default=None,
                    help="copy each finished scene folder here (e.g. a Drive folder)")
    a = ap.parse_args()

    for sp in a.spps:
        assert sp % a.buckets == 0 and sp >= a.buckets, \
            f"spp {sp} must be a multiple of --buckets ({a.buckets})"
    print("variant:", pick_variant(a.variant))
    os.makedirs(a.out, exist_ok=True)

    for sid in range(a.start, a.start + a.n_scenes):
        render_scene(f"proc_{sid:04d}",
                     lambda sid=sid: _build_proc(sid, a.res),
                     a.out, a.spps, a.buckets, a.ref_spp, a.chunk, sid, not a.no_aov)
        mirror_scene(a.out, a.mirror, f"proc_{sid:04d}")

    for path in a.xml:
        name = "xml_" + os.path.basename(os.path.dirname(os.path.abspath(path)))
        sid = zlib.crc32(name.encode()) % 100000
        render_scene(name, lambda p=path: _build_xml(p, a.res),
                     a.out, a.spps, a.buckets, a.ref_spp, a.chunk, sid, not a.no_aov)
        mirror_scene(a.out, a.mirror, name)


def _build_proc(sid, res):
    d, meta = make_procedural_scene(sid, res)
    return mi.load_dict(d), meta


def _build_xml(path, res):
    # Bitterli scenes expose $resx/$resy; fall back to the file's own resolution.
    try:
        scene = mi.load_file(path, resx=res, resy=res)
    except Exception:
        scene = mi.load_file(path)
    return scene, {"xml": path, "res": res}


if __name__ == "__main__":
    main()