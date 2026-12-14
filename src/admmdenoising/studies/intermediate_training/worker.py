"""Training-only PyTorch worker. Accepts a hashed train-v2 corpus, never evaluation files."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from admmdenoising.models.ffdnet import PRETRAINED_SHA256, HDRTransform, load_pretrained
from admmdenoising.paths import source_file

ARMS = ("uniform", "spatial")
DIST = ("raw-only", "mixed")
SEEDS = (62026, 62027, 62028)
ROOT = Path("train")
OUT = Path("export")
WEIGHTS = ROOT / "ffdnet_color.pth"


def sha(p):
    """Hash a checkpoint without materializing its contents in memory."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Read a staged JSON record into the worker."""
    return json.loads(p.read_text())


def save(p, data):
    """Stage a complete JSON record before replacing its destination."""
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    tmp.replace(p)


def stamp():
    """Timestamp a worker event in UTC."""
    return datetime.now(timezone.utc).isoformat()


def tree_hash(obj):
    """Stable logical digest independent of device, storage strides and torch.save filename."""
    h = hashlib.sha256()

    def add(x):
        """Hash nested state in a deterministic order, including tensor contents."""
        if isinstance(x, dict):
            h.update(b"{")
            for key in sorted(x):
                add(key)
                add(x[key])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(b"[")
            for v in x:
                add(v)
            h.update(b"]")
        elif torch.is_tensor(x):
            a = x.detach().cpu().contiguous().numpy()
            h.update(f"{a.dtype}/{a.shape}/".encode())
            h.update(a.tobytes())
        else:
            h.update((repr(x) + "\n").encode())

    add(obj)
    return h.hexdigest()


def draw(seed, update):
    """Return four reproducible pairs of observation and input-variant indices.

    The training seed and update number determine the batch independently of worker history.
    Both conditioning arms use these same example indices. The variant selects the raw image
    or an input to teacher call three or seven during mixed training.
    """
    assert seed in SEEDS and 0 <= update < 1000
    gen = np.random.default_rng(np.random.SeedSequence([seed, update]))
    return [[int(gen.integers(240)), int(gen.integers(3))] for _ in range(4)]


def sequence_hash(seed, stop=1000):
    """Fingerprint all draw indices up to the requested training update."""
    return hashlib.sha256(
        np.asarray([draw(seed, i) for i in range(stop)], dtype="<i4").tobytes()
    ).hexdigest()


def setup(corpus_sha):
    """Check the training payload and record the execution environment."""
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert sha(ROOT / "corpus.json") == corpus_sha and sha(WEIGHTS) == PRETRAINED_SHA256
    corpus = read(ROOT / "corpus.json")
    cfg = corpus["config"]
    assert (cfg["seeds"], cfg["arms"], cfg["distributions"]) == (
        list(SEEDS),
        list(ARMS),
        list(DIST),
    )
    assert [
        cfg[k] for k in ("size", "batch", "updates", "every", "knee", "white", "sigma_255", "steps")
    ] == [256, 4, 1000, 100, 0.12, 4, 15, [0, 3, 7]]
    assert cfg["optimizer"] == dict(lr=0.0001, betas=[0.9, 0.999], eps=1e-8, weight_decay=0)
    assert corpus["split"] == "train-v2" and corpus["pretrained_sha256"] == PRETRAINED_SHA256
    assert len(corpus["targets"]) == 40 and len(corpus["inputs"]) == 240
    assert len({r["entry"]["case"] for r in corpus["inputs"]}) == 240
    for r in corpus["inputs"]:
        e = r["entry"]
        assert e["split"] == "train-v2" and e["parent"] in corpus["targets"]
        assert set(r["arrays"]) == {"C", "y", "3", "7"}
        for key, f in r["arrays"].items():
            assert (
                f["file"] == e["case"] + "/" + key + ".npy" and sha(ROOT / f["file"]) == f["sha256"]
            )
    for p, f in corpus["targets"].items():
        assert f["file"] == p + "/target.npy" and sha(ROOT / f["file"]) == f["sha256"]
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    meta = dict(
        run_sha256=corpus["run_sha256"],
        corpus_sha256=corpus_sha,
        pretrained_sha256=sha(WEIGHTS),
        source={p.name: sha(p) for p in (Path(__file__), source_file("ffdnet.py"))},
        device=torch.cuda.get_device_name(0),
        gpu=hardware,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__,
        platform=platform.platform(),
        python=sys.version,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cuda_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        benchmark=torch.backends.cudnn.benchmark,
        threads=torch.get_num_threads(),
        workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        precision="float32 channels_last",
        config=cfg,
        order={str(s): sequence_hash(s) for s in SEEDS},
    )
    OUT.mkdir(exist_ok=True)
    if (OUT / "environment.json").exists():
        assert read(OUT / "environment.json") == meta
    else:
        save(OUT / "environment.json", meta)
    return corpus, meta


@lru_cache(128)
def frame(filename):
    """Map an input array read-only and validate its dtype and range."""
    a = np.load(ROOT / filename, mmap_mode="r", allow_pickle=False)
    assert a.dtype == np.float32 and np.isfinite(a).all()
    return a


def batch(corpus, dist, choices):
    """Pair raw or intermediate inputs with the same target and spatial conditioning."""
    images, targets, sigmas = [], [], []
    for i, v in choices:
        row = corpus["inputs"][i]
        key = ("y", "3", "7")[v if dist == "mixed" else 0]
        images.append(frame(row["arrays"][key]["file"]))
        sigmas.append(frame(row["arrays"]["C"]["file"]))
        targets.append(frame(corpus["targets"][row["entry"]["parent"]]["file"]))
    x, t, c = (np.stack(a) for a in (images, targets, sigmas))
    assert x.shape == t.shape == (4, 256, 256, 3) and c.shape == (4, 256, 256)
    assert c.min() > 0 and c.max() <= 75 / 255
    return (
        torch.from_numpy(x).permute(0, 3, 1, 2).cuda(),
        torch.from_numpy(t).permute(0, 3, 1, 2).cuda(),
        torch.from_numpy(c[:, None]).cuda(),
    )


def read_checkpoint(p):
    """Validate the checkpoint against its accompanying record before loading."""
    info = read(p.with_suffix(".json"))
    assert info["sha256"] == sha(p)
    state = torch.load(p, map_location="cpu", weights_only=True)
    assert info["update"] == state["update"] and info["state_sha256"] == tree_hash(state["state"])
    return state


class Pair:
    """Keep two conditioning arms synchronized on one distribution and training seed."""

    def __init__(self, corpus, env, dist, seed, ckpt=None):
        """Initialize identical pretrained models or restore a paired checkpoint."""
        assert dist in DIST and seed in SEEDS
        self.corpus, self.dist, self.seed = corpus, dist, seed
        self.provenance = dict(environment=env, distribution=dist, training_seed=seed)
        self.tag = f"{dist}-{seed}"
        torch.manual_seed(seed)
        self.models = {
            k: load_pretrained(WEIGHTS, "cuda").to(memory_format=torch.channels_last).train()
            for k in ARMS
        }
        init = {k: tree_hash(v.state_dict()) for k, v in self.models.items()}
        assert len(set(init.values())) == 1
        self.provenance["initial_model"] = init
        self.optim = {
            k: torch.optim.Adam(
                v.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0
            )
            for k, v in self.models.items()
        }
        self.update = 0
        self.logs = []
        self.timings = []
        self.seconds, self.peak = 0.0, 0
        self.transform = HDRTransform(0.12, 4.0)
        self.uniform = torch.full((1, 1, 1, 1), 15 / 255, device="cuda", dtype=torch.float32)
        if ckpt:
            obj = read_checkpoint(ckpt)
            assert obj["provenance"] == self.provenance
            state = obj["state"]
            self.update, self.logs = obj["update"], state["logs"]
            assert len(self.logs) == self.update and state["rng"]["draw_sha256"] == sequence_hash(
                seed, self.update
            )
            self.timings = obj["timings"]
            self.seconds, self.peak = obj["train_seconds"], obj["peak_allocated"]
            for k in ARMS:
                self.models[k].load_state_dict(state["model"][k], strict=True)
                self.optim[k].load_state_dict(state["adam"][k])
            torch.set_rng_state(state["rng"]["torch_cpu"])
            torch.cuda.set_rng_state(state["rng"]["torch_cuda"])
            assert tree_hash(self.state()) == tree_hash(state)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def state(self):
        """Collect both models and optimizer histories for consistent restart."""
        return dict(
            model={k: m.state_dict() for k, m in self.models.items()},
            adam={k: o.state_dict() for k, o in self.optim.items()},
            logs=self.logs,
            rng=dict(
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state(),
                batch_generator="numpy.default_rng(SeedSequence([seed, zero_based_update]))",
                training_seed=self.seed,
                next_update=self.update,
                draw_sha256=sequence_hash(self.seed, self.update),
            ),
        )

    def train(self, stop):
        """Advance both conditioning arms on identical draws and save progress."""
        assert self.update < stop <= 1000
        torch.cuda.synchronize()
        start = time.perf_counter()
        first = self.update
        for i in range(first, stop):
            choices = draw(self.seed, i)
            x, t, c = batch(self.corpus, self.dist, choices)
            log = dict(
                index=i, draw=choices, chosen=[v if self.dist == "mixed" else 0 for _, v in choices]
            )
            x, t = self.transform.encode(x), self.transform.encode(t)
            assert x.dtype == t.dtype == torch.float32
            for k, noise in (("uniform", self.uniform), ("spatial", c)):
                opt, model = self.optim[k], self.models[k]
                opt.zero_grad(set_to_none=True)
                y = model(x, noise)
                assert y.shape == t.shape and y.dtype == torch.float32
                loss = torch.nn.functional.l1_loss(y, t)
                loss.backward()
                grads = [p.grad for p in model.parameters()]
                assert all(g is not None for g in grads)
                norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
                values = torch.stack(
                    [
                        loss.detach(),
                        norm,
                        y.detach().amin(),
                        y.detach().amax(),
                        ((y < 0) | (y > 1)).float().mean(),
                    ]
                ).tolist()
                assert np.isfinite(values).all() and values[1] > 0
                opt.step()
                log[k] = dict(zip(("loss", "grad_l2", "min", "max", "clipped"), values))
            self.logs.append(log)
            self.update += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        self.seconds += elapsed
        self.peak = max(self.peak, torch.cuda.max_memory_allocated())
        self.timings.append(
            dict(
                start=first,
                stop=stop,
                seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(),
            )
        )

    def checkpoint(self, p):
        """Capture the paired model, optimizer and random generator states."""
        assert not p.exists() and not p.with_suffix(".json").exists()
        state = self.state()
        for k in ARMS:
            assert all(torch.isfinite(v).all().item() for v in state["model"][k].values())
            assert all(v["step"].item() == self.update for v in state["adam"][k]["state"].values())
        value = dict(
            provenance=self.provenance,
            update=self.update,
            state=state,
            timings=self.timings,
            peak_allocated=self.peak,
            train_seconds=self.seconds,
        )
        tmp = p.with_suffix(".tmp")
        torch.save(value, tmp)
        tmp.replace(p)
        info = dict(
            pair=self.tag,
            update=self.update,
            sha256=sha(p),
            bytes=p.stat().st_size,
            state_sha256=tree_hash(state),
            model={k: tree_hash(v) for k, v in state["model"].items()},
            train_seconds=self.seconds,
            peak_bytes=self.peak,
            utc=stamp(),
        )
        save(p.with_suffix(".json"), info)
        read_checkpoint(p)
        return info


def pilot(corpus, env):
    # The continuous branch supplies the first 16 updates of the production pair.
    # Only the interrupted replay is diagnostic. Compare every tensor and RNG byte.
    """Compare uninterrupted training with a checkpoint restart after five updates."""
    p = OUT / "pilot-continuous.pt"
    a = Pair(corpus, env, "raw-only", SEEDS[0])
    a.train(4)
    a.train(16)
    straight = a.checkpoint(p)
    del a
    b = Pair(corpus, env, "raw-only", SEEDS[0])
    b.train(5)
    cut = OUT / "pilot-interrupt.pt"
    interrupted = b.checkpoint(cut)
    del b
    resumed = Pair(corpus, env, "raw-only", SEEDS[0], cut)
    resumed.train(16)
    after = resumed.checkpoint(OUT / "pilot-resumed.pt")
    # A successful restart must reproduce optimizer and random state as well as the final weights.
    assert straight["state_sha256"] == after["state_sha256"] and straight["model"] == after["model"]
    sec = read_checkpoint(p)["timings"][-1]["seconds"] / 12
    result = dict(
        continuous=straight,
        interrupted=interrupted,
        resumed=after,
        exact=True,
        comparison="weights, Adam states, draws, losses, gradients, ranges and RNG",
        warm_pair_seconds=sec,
        projected_train_seconds=sec * 6000,
        free_bytes=shutil.disk_usage(".").free,
        environment=env,
        utc=stamp(),
    )
    save(OUT / "pilot.json", result)
    return result


def train(corpus, env, limit):
    """Resume each distribution and seed pair up to the shared time limit."""
    result = read(OUT / "pilot.json")
    assert result["exact"] and env == result["environment"]
    deadline = time.monotonic() + limit
    for dist in DIST:
        for seed in SEEDS:
            tag = f"{dist}-{seed}"
            paths = [OUT / f"{tag}-{j:04d}.pt" for j in range(100, 1001, 100)]
            have = [p for p in paths if p.with_suffix(".json").exists()]
            assert have == paths[: len(have)]
            if have:
                last = have[-1]
                assert read_checkpoint(last)["provenance"]["environment"] == env
                if last == paths[-1]:
                    continue
            else:
                last = OUT / "pilot-continuous.pt" if tag == "raw-only-62026" else None
            pair = Pair(corpus, env, dist, seed, last)
            for p in paths[len(have) :]:
                if (
                    time.monotonic() + result["warm_pair_seconds"] * 125 > deadline
                    or (OUT / "pause").exists()
                ):
                    print("Paused before", p, flush=True)
                    return
                assert shutil.disk_usage(".").free > 2e9
                pair.train(int(p.stem[-4:]))
                info = pair.checkpoint(p)
                print(stamp(), p.name, round(info["train_seconds"], 3), flush=True)
            del pair
    save(OUT / "done.json", dict(utc=stamp(), updates=12000, files=60))


if __name__ == "__main__":
    action, checksum, seconds = sys.argv[1:]
    corpus, env = setup(checksum)
    if action == "pilot":
        print(json.dumps(pilot(corpus, env)))
    elif action == "train":
        train(corpus, env, int(seconds))
    else:
        raise ValueError(action)
