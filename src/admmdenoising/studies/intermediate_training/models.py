"""Verify exported checkpoints before any local inference. Reconstruct every minibatch independently."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

from admmdenoising.models.ffdnet import ColorFFDNet, load_pretrained
from admmdenoising.paths import source_file

from .data import (
    ART,
    CFG,
    REPORT,
    RUN,
    WEIGHTS,
    budget,
    check,
    digest,
    entries,
    immutable,
    read_json,
    sha256,
    stage,
    verify,
)
from .worker import ARMS, DIST, SEEDS, read_checkpoint, tree_hash

EXPORT = ART / "export"
PAIRS = [f"{d}-{s}" for d, s in product(DIST, SEEDS)]


def identity(tag):
    """Split a registered pair name into training distribution and seed."""
    check(tag in PAIRS, tag)
    dist, n = tag.rsplit("-", 1)
    return dist, int(n)


def draws(seed, count=1000):
    # Independently generate all four interleaved (index, variant) pairs.
    """Reconstruct each four-example minibatch independently of the training worker."""
    result = np.empty((count, 4, 2), dtype="<i4")
    for i in range(count):
        # Each update starts its own random stream. Replaying an update never depends on how many
        # draws earlier updates consumed.
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, i])))
        for b in range(4):
            result[i, b, 0] = rng.integers(low=0, high=240)
            result[i, b, 1] = rng.integers(low=0, high=3)
    return result


def inspect(tag, step, initial, order, full=None):
    """Check the saved update, weights and draw history against the expected training run."""
    dist, seed = identity(tag)
    pilot = read_json(REPORT / "training-pilot.json")
    env = pilot["environment"]
    check(
        env["run_sha256"] == sha256(RUN)
        and env["config"] == CFG
        and env["pretrained_sha256"] == sha256(WEIGHTS)
        and env["corpus_sha256"] == sha256(REPORT / "corpus.json")
        and env["order"][str(seed)] == digest(order),
        "Environmental identity",
    )
    path = EXPORT / f"{tag}-{step:04d}.pt"
    info = read_json(path.with_suffix(".json"))
    check(info["pair"] == tag and path.stat().st_size == info["bytes"], path)
    obj = read_checkpoint(path)
    prov = obj["provenance"]
    check(
        prov
        == dict(
            environment=env,
            distribution=dist,
            training_seed=seed,
            initial_model={a: initial for a in ARMS},
        ),
        "Incorrect initialization",
    )
    state = obj["state"]
    logs, rng = state["logs"], state["rng"]
    check(
        len(logs) == obj["update"] == step == rng["next_update"]
        and rng["training_seed"] == seed
        and rng["draw_sha256"] == digest(order[:step]),
        "RNG",
    )
    if full:
        check(logs == full["logs"][:step], path)
    check(
        [r["index"] for r in logs] == list(range(step))
        and [r["draw"] for r in logs] == order[:step].tolist(),
        path,
    )
    chosen = order[:step, :, 1] if dist == "mixed" else np.zeros((step, 4), int)
    check(np.array_equal([r["chosen"] for r in logs], chosen), path)
    for arm in ARMS:
        model, adam = state["model"][arm], state["adam"][arm]
        check(
            tree_hash(model) == info["model"][arm] and info["model"][arm] != initial, "Model digest"
        )
        net = ColorFFDNet()
        net.load_state_dict(model, strict=True)
        check(
            len(adam["state"]) == len(model)
            and all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in model.values()),
            path,
        )
        (group,) = adam["param_groups"]
        check(
            group["lr"] == 1e-4
            and tuple(group["betas"]) == (0.9, 0.999)
            and group["eps"] == 1e-8
            and group["weight_decay"] == 0
            and not group["amsgrad"],
            path,
        )
        for j, w in zip(group["params"], model.values(), strict=True):
            a = adam["state"][j]
            check(
                a["step"].item() == step
                and all(
                    a[k].shape == w.shape and torch.isfinite(a[k]).all()
                    for k in ("exp_avg", "exp_avg_sq")
                ),
                path,
            )
        check(
            all(
                np.isfinite(list(r[arm].values())).all()
                and r[arm]["grad_l2"] > 0
                and 0 <= r[arm]["clipped"] <= 1
                and r[arm]["min"] < r[arm]["max"]
                for r in logs
            ),
            path,
        )
    check(
        obj["train_seconds"] == info["train_seconds"] > 0
        and obj["peak_allocated"] == info["peak_bytes"] > 0,
        path,
    )
    return obj, dict(**info, path=path.as_posix(), order_sha256=digest(order[:step]))


def verified_pair(tag):
    """Load a final pair only after replaying its expected initialization and draws."""
    _, seed = identity(tag)
    init = tree_hash(load_pretrained(WEIGHTS, "cpu").state_dict())
    return inspect(tag, 1000, init, draws(seed))


def verify_export():
    """Reconcile worker exports and training histories with the model registry."""
    torch.set_num_threads(1)
    train = entries("train-v2")
    manifest = read_json(REPORT / "remote-exports.json")
    files = manifest["files"]
    check(
        len(files) == 63 and manifest["pilot"] == sha256(REPORT / "training-pilot.json"),
        "Export ledger",
    )
    stage(
        "verify-models",
        [source_file("e09_models.py"), source_file("e09_worker.py")],
        exports=sha256(REPORT / "remote-exports.json"),
    )
    for k, f in files.items():
        check(f == read_json(EXPORT / (k + ".json")), k)
        verify(EXPORT / (k + ".pt"), f["sha256"])
    initial = tree_hash(load_pretrained(WEIGHTS, "cpu").state_dict())
    orders = {s: draws(s) for s in SEEDS}
    records, models, errors, histories = [], [], [], {}
    for tag in PAIRS:
        dist, seed = identity(tag)
        obj, info = inspect(tag, 1000, initial, orders[seed])
        records.append(info)
        state = obj["state"]
        if tag == PAIRS[0]:
            check(
                read_checkpoint(EXPORT / "pilot-continuous.pt")["state"]["logs"]
                == state["logs"][:16],
                "Pilot continuity",
            )
        for step in range(100, 1000, 100):
            _, r = inspect(tag, step, initial, orders[seed], state)
            records.append(r)
        for arm in ARMS:
            models.append(
                dict(
                    id=tag + "-" + arm,
                    training_seed=seed,
                    conditioning=arm,
                    distribution=dist,
                    update=1000,
                    checkpoint=info["path"],
                    checkpoint_sha256=info["sha256"],
                    model_sha256=info["model"][arm],
                    state_path=["state", "model", arm],
                    architecture="admmdenoising.models.ffdnet.ColorFFDNet",
                    pretrained_sha256=sha256(WEIGHTS),
                    initial_state_sha256=initial,
                    corpus_sha256=sha256(REPORT / "corpus.json"),
                    draw_sha256=digest(orders[seed]),
                    sigma_255=15,
                    alpha_C=0.9 if arm == "spatial" else 0,
                    white=4.0,
                    knee=0.12,
                    solver=dict(
                        single=dict(step=1),
                        scalar=dict(step=8, rho=1.0, alpha_W=0),
                        firefly=dict(step=8, rho=1.0, alpha_W=0.9),
                    ),
                    next_eligible=["single", "firefly"],
                    status="verified",
                )
            )
        histories[tag] = state["logs"]
        print(tag, info["train_seconds"], budget(), flush=True)
    check(len(records) == 60 and len({m["model_sha256"] for m in models}) == 12, "Model count")
    for seed in SEEDS:
        raw = histories[f"raw-only-{seed}"]
        mixed = histories[f"mixed-{seed}"]
        check([r["draw"] for r in raw] == [m["draw"] for m in mixed], "Unequal seed pairing")
    immutable(
        REPORT / "checkpoint-index.json",
        dict(
            checkpoints=sorted(records, key=lambda x: (x["pair"], x["update"])),
            pilot_files={k: f for k, f in files.items() if k.startswith("pilot-")},
        ),
    )
    immutable(
        REPORT / "model-registry.json",
        dict(
            run=CFG["id"],
            models=models,
            protocol="Fixed 1k. Use all paired seeds. Average scores only. Scalar rho=1 identity diagnostic.",
            input="Raw linear RGB, fixed original firefly map derived from the low-spp observation.",
            distribution_order=list(DIST),
            seed_order=list(SEEDS),
            paired_batch_size=4,
            checkpoint_index=sha256(REPORT / "checkpoint-index.json"),
            training_split="train-v2",
            evaluation_split="dev-v2",
            model_count=len(models),
            selection=None,
        ),
    )
    from .tables import table

    table(
        "losses.csv.gz",
        (
            dict(
                distribution=tag.rsplit("-", 1)[0],
                training_seed=identity(tag)[1],
                conditioning=arm,
                update=r["index"] + 1,
                **r[arm],
            )
            for tag in PAIRS
            for r in histories[tag]
            for arm in ARMS
        ),
    )
    table(
        "batches.csv.gz",
        (
            dict(
                training_seed=seed,
                zero_based_update=i,
                slot=b,
                observation=int(idx),
                case=train[idx]["case"],
                draw=int(v),
                raw_step=0,
                mixed_step=CFG["steps"][v],
            )
            for seed, order in orders.items()
            for i, draw in enumerate(order)
            for b, (idx, v) in enumerate(draw)
        ),
    )
    stats = dict(
        checkpoints=60,
        pilot_checkpoints=3,
        models=12,
        paired_updates=6000,
        model_updates=12000,
        matched_draws=12000,
        training_cases=len(train),
        initial=initial,
        order={str(s): digest(order) for s, order in orders.items()},
        seconds=sum(r["train_seconds"] for r in records if r["update"] == 1000),
        peak_bytes=max(r["peak_bytes"] for r in records),
        errors=errors,
        registry=sha256(REPORT / "model-registry.json"),
    )
    immutable(REPORT / "training-verification.json", stats)
    print(stats)


if __name__ == "__main__":
    verify_export()
